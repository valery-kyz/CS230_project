"""Compare a learned stint encoder with and without a fixed PCA bypass."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
from math import sqrt
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from experiments.stints_ridge_pairs.data import DEFAULT_DATA_DIR, check_audit_split_separation, load_split
from experiments.stints_ridge_pairs.model import PLAYER_WIDTH, StintPairModel
from experiments.stints_ridge_pairs.run import (
    Settings,
    as_tensors,
    evaluate,
    fit_pair,
    paired_intervals,
    plot_history,
    predict,
    write_report,
)


DEFAULT_OFFSET_DIR = Path(__file__).resolve().parent / "outputs" / "context_ridge"
DEFAULT_SETTINGS = Settings(batch_size=1024, epochs=20, patience=5, threads=4)
LABELS = {
    "ridge": "Context ridge",
    "encoder_only": "Learned encoder",
    "encoder_pca_skip": "Learned encoder + PCA bypass",
}


class PlayerEncoder(nn.Sequential):
    """Add a frozen projection of the original profile to the learned code."""

    def __init__(self, original: nn.Sequential, pca: tuple[Tensor, Tensor] | None):
        super().__init__(original[0], nn.GELU(), original[2], nn.GELU())
        center, basis = (None, None) if pca is None else pca
        self.register_buffer("pca_center", center)
        self.register_buffer("pca_basis", basis)

    def forward(self, profiles: Tensor) -> Tensor:
        learned = super().forward(profiles)
        if self.pca_basis is None:
            return learned
        bypass = (profiles - self.pca_center) @ self.pca_basis
        return (learned + bypass) / sqrt(2.0)


def make_model(pca: tuple[Tensor, Tensor] | None = None) -> StintPairModel:
    model = StintPairModel(attention=False)
    model.player_encoder = PlayerEncoder(model.player_encoder, pca)
    return model


def fit_pca(train_profiles: np.ndarray, seed: int) -> tuple[tuple[Tensor, Tensor], dict]:
    """Fit PCA on one row per training profile and scale its code on train only."""
    if len(train_profiles) <= PLAYER_WIDTH:
        raise ValueError(f"At least {PLAYER_WIDTH + 1} training profiles are required")
    centered = train_profiles.astype(np.float64)
    center = centered.mean(axis=0)
    centered -= center
    values, vectors = np.linalg.eigh(centered.T @ centered)
    basis = vectors[:, -PLAYER_WIDTH:][:, ::-1]
    pca_rms = sqrt(np.square(centered @ basis).mean())
    if not np.isfinite(pca_rms) or pca_rms == 0:
        raise ValueError("Train PCA requires nonconstant finite player profiles")

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        initial_encoder = make_model().player_encoder
        learned_rms = initial_encoder(torch.from_numpy(train_profiles)).square().mean().sqrt().item()
    multiplier = learned_rms / pca_rms
    pca = (
        torch.from_numpy(center.astype(np.float32)),
        torch.from_numpy(np.ascontiguousarray(basis * multiplier, dtype=np.float32)),
    )
    return pca, {
        "dimensions": PLAYER_WIDTH,
        "training_profiles": len(train_profiles),
        "explained_train_variance": float(values[-PLAYER_WIDTH:].sum() / values.sum()),
        "initial_encoder_rms": learned_rms,
        "pca_multiplier": multiplier,
    }


def load_aligned(data_dir: Path, offset_dir: Path, name: str, settings: Settings):
    from .types import load_context_offsets

    split = load_split(data_dir, name, min_stint_seconds=settings.min_stint_seconds)
    offsets = load_context_offsets(offset_dir, name, settings.seed)
    expected = {
        "game_ids": split.game_ids.astype(str),
        "stint_ids": split.stint_ids.astype(str),
        "margin": split.margin,
        "duration_seconds": split.duration_seconds,
    }
    for key, value in expected.items():
        if not np.array_equal(offsets[key], value):
            raise ValueError(f"{name} context ridge {key} does not align to the prepared stints")
    rates = np.asarray(offsets["ridge_context_rate"], dtype=np.float32)
    if rates.shape != (len(split),) or not np.isfinite(rates).all():
        raise ValueError(f"{name} context ridge rates must be finite and align to the prepared stints")
    return split, as_tensors(split, rates)


def report_setup(output: Path, pca_info: dict) -> None:
    report = output / "RESULTS.md"
    original = report.read_text()
    setup = (
        "## Model setup\n\n"
        "- Both pair models start at the same frozen context-ridge prediction. "
        "The training correction uses out-of-fold ridge rates with entire games held out.\n"
        "- Both models use a 507-to-64-to-64 player encoder with GELU, four learned projections of "
        "the full 64-by-64 player outer product, separate teammate and opponent scoring heads, "
        "and equal weighting within each pair group.\n"
        "- The fixed bypass sends 64 principal components of the original 507 features to the pair scorer. "
        f"PCA used {pca_info['training_profiles']:,} training profiles, one per player, season, and phase, and retained "
        f"{pca_info['explained_train_variance']:.1%} of their variance. The bypass and initialized learned "
        "code have the same root mean square on training profiles. Their sum is divided by the square root of two.\n"
        "- The loss is duration-aware Huber on the point margin. The development loss selects checkpoints.\n\n"
    )
    report.write_text(original.replace("## Overall comparison\n", setup + "## Overall comparison\n", 1))


def run(data_dir: Path, offset_dir: Path, output: Path, settings: Settings) -> dict:
    if min(settings.batch_size, settings.epochs, settings.patience, settings.threads) < 1:
        raise ValueError("Batch size, epoch count, patience, and thread count must be positive")
    if settings.min_stint_seconds != 0:
        raise ValueError("Use all positive-duration stints to match the context ridge artifacts")
    output = output.resolve()
    if output.is_relative_to(data_dir.resolve()) or output.is_relative_to(offset_dir.resolve()):
        raise ValueError("Store model outputs separately from prepared data and context ridge artifacts")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings.threads)

    print("Reading train and development stints and context ridge offsets", flush=True)
    check_audit_split_separation(data_dir, splits=("train", "dev"))
    train, train_t = load_aligned(data_dir, offset_dir, "train", settings)
    dev, dev_t = load_aligned(data_dir, offset_dir, "dev", settings)
    pca, pca_info = fit_pca(train.profiles, settings.seed)

    _, game_index = np.unique(train.game_ids, return_inverse=True)
    grouped_rows = torch.from_numpy(np.argsort(game_index, kind="stable")).split(np.bincount(game_index).tolist())
    selected, histories, best_epochs = {}, {}, {}
    for name, projection in (("encoder_only", None), ("encoder_pca_skip", pca)):
        selected[name], best_epochs[name], histories[name] = fit_pair(
            name, train_t, dev_t, settings, output,
            model_factory=partial(make_model, projection), grouped_rows=grouped_rows,
        )

    print("Evaluating the selected models on held-out test games", flush=True)
    check_audit_split_separation(data_dir)
    test, test_t = load_aligned(data_dir, offset_dir, "test", settings)
    splits = {"train": train, "dev": dev, "test": test}
    metrics = {key: {} for key in LABELS}
    for name, tensors in (("dev", dev_t), ("test", test_t)):
        split = splits[name]
        baseline = (tensors.minutes * tensors.ridge_rate).numpy()
        predictions = {"ridge": baseline}
        predictions.update({arm: predict(model, tensors, settings.batch_size) for arm, model in selected.items()})
        for arm, values in predictions.items():
            metrics[arm][name] = evaluate(split, values, baseline)
        np.savez_compressed(
            output / f"{name}_predictions.npz",
            **predictions,
            game_ids=split.game_ids.astype(str),
            stint_ids=split.stint_ids.astype(str),
            margin=split.margin,
            duration_seconds=split.duration_seconds,
        )

    result = dict(
        data_dir=str(data_dir.resolve()),
        context_offset_dir=str(offset_dir.resolve()),
        settings=asdict(settings),
        pca=pca_info,
        best_epochs=best_epochs,
        histories=histories,
        splits={
            name: dict(stints=len(split), games=len(np.unique(split.game_ids)),
                       first_date=str(split.dates.min())[:10], last_date=str(split.dates.max())[:10])
            for name, split in splits.items()
        },
        metrics=metrics,
        paired_test_intervals=paired_intervals(test, predictions, settings.seed),
    )
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_history(output, histories, LABELS)
    write_report(output, result, LABELS, "Fixed PCA bypass into the stint pair scorer")
    report_setup(output, pca_info)
    print(f"Results written to {output}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--context-offset-dir", type=Path, default=DEFAULT_OFFSET_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS.batch_size)
    parser.add_argument("--epochs", type=int, default=DEFAULT_SETTINGS.epochs)
    parser.add_argument("--patience", type=int, default=DEFAULT_SETTINGS.patience)
    parser.add_argument("--seed", type=int, default=DEFAULT_SETTINGS.seed)
    parser.add_argument("--threads", type=int, default=DEFAULT_SETTINGS.threads)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_SETTINGS.learning_rate)
    args = vars(parser.parse_args())
    run(args.pop("data_dir"), args.pop("context_offset_dir"), args.pop("output_dir"), Settings(**args))


if __name__ == "__main__":
    main()
