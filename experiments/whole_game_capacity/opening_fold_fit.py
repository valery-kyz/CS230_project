"""Fit a matched ridge hybrid or standalone model for a historical season opening."""

import argparse
from functools import partial
import json

from nba_lineup_demo.models.coplay import build_ridge_coplay_attention
from .midseason_fit import fit_hybrid, fit_prepared
from .opening_fallback_data import ROOT as FALLBACK_ROOT
from .opening_fold_data import FOLDS, ROOT
from .standalone_fit import fit_checkpoint
from .teammate_projection_fit import VARIANTS
from .teammate_projection_model import TANH_MLP_VARIANTS, build_projection_hybrid


MODELS = ("original", *VARIANTS, *TANH_MLP_VARIANTS, "standalone_42", "standalone_142")
PROFILE_ROOTS = {"opening": ROOT, "opening-fill": FALLBACK_ROOT, "asof": ROOT.parent / "opening_asof"}


def train(season, model, training_profiles="opening"):
    if season == "2026-27" and training_profiles != "asof":
        raise ValueError("Use the midseason fitter for the 2026–27 opening and opening-fill protocols")
    folder = PROFILE_ROOTS[training_profiles] / season
    if training_profiles == "asof":
        manifest = json.loads((folder / "data" / "manifest.json").read_text())
        if manifest.get("profile_timing") != "asof-missing":
            raise ValueError(f"Expected profiles calculated before each game date at {folder}")
    seed = 142 if model == "standalone_142" else 42
    if model in ("standalone_42", "standalone_142"):
        fit = partial(fit_checkpoint, "0", seed)
    else:
        builder = (build_ridge_coplay_attention if model == "original"
                   else partial(build_projection_hybrid, model))
        fit = partial(fit_hybrid, build_model=builder)
    fit_prepared(folder / "data", folder / model, seed, fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", required=True, choices=(*FOLDS, "2026-27"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--training-profiles", choices=PROFILE_ROOTS, default="opening")
    args = parser.parse_args()
    train(args.season, args.model, args.training_profiles)
