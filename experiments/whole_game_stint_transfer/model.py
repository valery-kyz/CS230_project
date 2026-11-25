"""Apply a frozen whole-game player backbone to a five-on-five stint."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from whole_game.models.coplay import CoplayWholeGameModel
from whole_game.models.win_model import WinModel, load_model


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "whole_game_training_seasons" / "outputs" / "historical" / "ridge_residual" / "best.pt"
)
FEATURE_MODES = ("learned", "uniform", "projection_only")
LINEUP_SIZE = 5
PLAYER_WIDTH = 507
POOL_WIDTH = 32
MATCHUP_WIDTH = 4 * POOL_WIDTH


def load_transfer_model(checkpoint: Path = DEFAULT_CHECKPOINT) -> WinModel:
    """Restore the frozen BCE ridge-correction model without changing its file."""
    model = load_model(checkpoint)
    backbone = model.backbone
    if (
        not isinstance(backbone, CoplayWholeGameModel)
        or model.config["objective"] != "bce"
        or backbone.config["prior_mode"] != "coplay"
        or backbone.projection.in_features != PLAYER_WIDTH
        or backbone.projection.out_features != POOL_WIDTH
    ):
        raise ValueError("Require the 507-to-32 observed-co-play BCE checkpoint")
    return model.requires_grad_(False)


def _extraction_backbone(model: WinModel, mode: str) -> CoplayWholeGameModel:
    backbone = model.backbone
    if mode == "uniform":
        # Deep-copy only the control so the trained backbone still serves all
        # other comparisons. Zero Q while keeping K, V and later layers frozen.
        backbone = deepcopy(backbone).eval()
        with torch.no_grad():
            for block in (backbone.teammate_attention, backbone.opponent_attention):
                attention = block.attention
                attention.in_proj_weight[:attention.embed_dim].zero_()
                attention.in_proj_bias[:attention.embed_dim].zero_()
    elif any(module.training for module in backbone.modules()):
        backbone = deepcopy(backbone).eval()
    return backbone


def _extract_teams(backbone: CoplayWholeGameModel, home: torch.Tensor, away: torch.Tensor, mode: str):
    if mode == "projection_only":
        return backbone.projection(home).mean(dim=1), backbone.projection(away).mean(dim=1)
    weights = home.new_full(home.shape[:2], 1.0 / LINEUP_SIZE)
    # Everyone shares the same time within a stint, so all overlap minutes
    # cancel when the original attention block normalizes each prior row.
    overlap = home.new_ones((len(home), LINEUP_SIZE, LINEUP_SIZE))
    return backbone.extract_teams(home, away, weights, weights, overlap, overlap, overlap)


@torch.inference_mode()
def extract_stint_features(
    model: WinModel, split, mode: str = "learned", batch_size: int = 1024,
) -> np.ndarray:
    """Return float32 rows of home, away, difference, and product team pools."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unknown transfer mode {mode!r}. Use one of {FEATURE_MODES}.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    backbone = _extraction_backbone(model, mode)
    parameter = backbone.projection.weight
    profiles = torch.as_tensor(split.profiles, dtype=parameter.dtype, device=parameter.device)
    home = torch.as_tensor(split.home_index, dtype=torch.long, device=parameter.device)
    away = torch.as_tensor(split.away_index, dtype=torch.long, device=parameter.device)
    if profiles.ndim != 2 or profiles.shape[1] != PLAYER_WIDTH:
        raise ValueError("Expected 507 features per player profile")
    if home.ndim != 2 or home.shape[1] != LINEUP_SIZE or away.shape != home.shape:
        raise ValueError("Require matching five-player home and away lineups")
    result = np.empty((len(home), MATCHUP_WIDTH), dtype=np.float32)
    for start in range(0, len(home), batch_size):
        rows = slice(start, start + batch_size)
        home_pool, away_pool = _extract_teams(backbone, profiles[home[rows]], profiles[away[rows]], mode)
        result[rows] = backbone._pair_features(home_pool, away_pool).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Frozen player backbone produced nonfinite stint features")
    return result


@torch.inference_mode()
def score_stint_features(model: WinModel, features: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Reuse the original game correction scorer without the whole-game ridge offset."""
    if batch_size < 1 or features.ndim != 2 or features.shape[1] != MATCHUP_WIDTH:
        raise ValueError("Require a positive batch size and 128 matchup features")
    backbone = _extraction_backbone(model, "learned")
    parameter = backbone.projection.weight
    result = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), batch_size):
        rows = slice(start, start + batch_size)
        x = torch.as_tensor(features[rows], dtype=parameter.dtype, device=parameter.device)
        home, away = x[:, :POOL_WIDTH], x[:, POOL_WIDTH:2 * POOL_WIDTH]
        reverse = backbone._pair_features(away, home)
        correction = (backbone.scorer(x) - backbone.scorer(reverse)).squeeze(-1) + backbone.home_bias
        result[rows] = correction.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Frozen game scorer produced nonfinite stint logits")
    return result
