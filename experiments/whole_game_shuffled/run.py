"""Retrain fixed whole-game models after shuffling games before partitioning.

The data builder refits preprocessing on each new training partition. All
selected models are frozen before test inference. Existing chronological
experiments are read-only references.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from model.common import REPOSITORY_ROOT, file_hash, write_json
from model.diagnose import fit_ridge
from model.torch_model import configure_runtime
from whole_game.models import train as margin_api
from whole_game.models import win_experiment as win_api
from whole_game.models import set_attention_experiment as set_api
from whole_game.models.evaluate_win_loss import classification
from whole_game.models.set_attention_minutes import SetAttentionMinutesModel, load_model as load_set
from whole_game.models.win_model import WinModel, load_model as load_win, probability_metrics

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(epochs=150, batch_size=64, learning_rate=.001, patience=20,
                min_delta=.0001, margin_weight=1., delta_points=10., dropout=.25,
                device="cpu", threads=4, checkpoint_metric="dev_log_loss")
VARIANTS = {
    "mean_pool": dict(label="Pooled MLP, BCE", architecture="mlp", model=dict(
        encoder_hidden_dim=32, embedding_dim=8, head_hidden_dims=[16, 8], feature_count=507, dropout=.25)),
    "cross_minutes": dict(label="Self/cross-attention, individual minutes", architecture="attention", model=dict(
        prior_mode="minutes", embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
        attention_dropout=.1, head_hidden_dims=[64, 32], feature_count=507, dropout=.25)),
    "set_fixed_minutes": dict(label="Set attention, exact minute pooling", architecture="set", model=dict(
        feature_count=507, **set_api.MODEL)),
    "cross_coplay": dict(label="Self/cross-attention, observed co-play", architecture="attention", model=dict(
        prior_mode="coplay", embedding_dim=32, attention_heads=4, ffn_hidden_dim=64,
        attention_dropout=.1, head_hidden_dims=[64, 32], feature_count=507, dropout=.25)),
}
CORE = ("home", "away", "home_weights", "away_weights")
GRAPHS = ("home_coplay", "away_coplay", "cross_coplay")
SOURCE_FILES = ("run.py", "prepare.py")
OLD_SOURCES = ("whole_game/models/network.py", "whole_game/models/coplay.py",
    "whole_game/models/set_attention.py", "whole_game/models/set_attention_minutes.py",
    "whole_game/models/train.py", "whole_game/models/train_coplay.py",
    "whole_game/models/train_robust.py", "whole_game/models/win_model.py",
    "whole_game/models/win_experiment.py", "whole_game/models/set_attention_experiment.py",
    "whole_game/data_engineering/features.py", "model/torch_model.py", "model/diagnose.py")


def read(path):
    return json.loads(Path(path).read_text())


class GameData:
    def __init__(self, arrays, audit, source_indices):
        self.__dict__.update(arrays)
        self.audit, self.source_indices = audit, source_indices

    def __len__(self):
        return len(self.score)


def load_split(directory, split, limit=None):
    directory = Path(directory)
    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(CORE + GRAPHS + ("score",)):
            raise ValueError("Expected aligned roster, minutes, graph and final-margin arrays")
        arrays = {key: archive[key] for key in archive.files}
    audit = pd.read_parquet(directory / f"{split}_audit.parquet").sort_values("array_index").reset_index(drop=True)
    indices = np.load(directory / f"{split}_source_indices.npy", allow_pickle=False)
    n = len(arrays["score"])
    if (len(audit) != n or indices.shape != (n,) or indices.dtype != np.int64
            or not np.array_equal(audit.array_index, np.arange(n))
            or audit.game_id.isna().any() or audit.game_id.duplicated().any()
            or not audit.split.eq(split).all() or len(np.unique(indices)) != n
            or not np.array_equal(indices, audit.source_cohort_index)):
        raise ValueError("Game/source row alignment failed")
    if (any(v.dtype != np.float32 or not np.isfinite(v).all() or len(v) != n for v in arrays.values())
            or arrays["score"].ndim != 1 or np.any(arrays["score"] == 0)
            or not np.array_equal(arrays["score"], audit.home_points - audit.away_points)):
        raise ValueError("Invalid finite arrays or final margins")
    h = arrays["home"]
    if h.ndim != 3 or h.shape != arrays["away"].shape or h.shape[2] != 507:
        raise ValueError("Require matching 507-feature whole-game rosters")
    for side in ("home", "away"):
        weights = arrays[side + "_weights"]
        if (weights.shape != h.shape[:2] or np.any(weights < 0)
                or not np.allclose(weights.sum(1), 1, atol=1e-5)
                or np.any(arrays[side][weights == 0] != 0)):
            raise ValueError("Minute weights or padding invalid")
    if any(arrays[key].shape != (n, h.shape[1], h.shape[1]) or np.any(arrays[key] < 0) for key in GRAPHS):
        raise ValueError("Invalid observed overlap matrices")
    if limit is not None:
        arrays = {k: v[:limit].copy() for k, v in arrays.items()}
        audit, indices = audit.iloc[:limit].copy(), indices[:limit].copy()
    return GameData(arrays, audit, indices)


def disjoint(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(splits[a].audit.game_id) & set(splits[b].audit.game_id):
                raise ValueError("Games cross partitions")


def new_model(variant, training_margin):
    info = VARIANTS[variant]
    if info["architecture"] == "set":
        model = SetAttentionMinutesModel(**info["model"])
    else:
        model = WinModel(info["architecture"], info["model"], "bce", float(np.std(training_margin, dtype=float)))
    model.initialize_offsets(training_margin)
    return model


def restore(variant, checkpoint):
    return (load_set if VARIANTS[variant]["architecture"] == "set" else load_win)(checkpoint)


def predict(model, data, variant, batch_size=64, *, venue_sign=1.):
    architecture = VARIANTS[variant]["architecture"]
    if architecture == "set":
        from whole_game.models.set_attention_minutes import predict as infer_set
        return infer_set(model, *(getattr(data, k) for k in CORE), batch_size=batch_size, venue_sign=venue_sign)
    return win_api.infer(model, win_api.inputs(data, architecture), batch_size, venue_sign=venue_sign)[0]


def save_predictions(folder, split, data, values, *, margins=False):
    np.savez(folder / f"{split}_predictions.npz", **{
        "margin" if margins else "logits": values, "target_margin": data.score,
        "source_indices": data.source_indices, "game_ids": data.audit.game_id.astype(str).to_numpy(dtype=str)})


def fit_one(task):
    seed, variant, data_dir, folder, smoke = task
    data_dir, folder = Path(data_dir), Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    runtime = configure_runtime("cpu", seed, SETTINGS["threads"])
    splits = {s: load_split(data_dir, s, (128 if s == "train" else 64) if smoke else None) for s in ("train", "dev")}
    disjoint(splits)
    model = new_model(variant, splits["train"].score)
    settings = dict(SETTINGS, epochs=2) if smoke else dict(SETTINGS)
    count = sum(p.numel() for p in model.parameters())
    write_json(folder / "config.json", dict(variant=variant, seed=seed, settings=settings,
        runtime=runtime, data_dir=str(data_dir), model_config=model.config, parameters=count,
        test_used_during_training=False, smoke_test_only=smoke))
    with (folder / "training.log").open("w") as stream, contextlib.redirect_stdout(stream):
        if VARIANTS[variant]["architecture"] == "set":
            history = set_api.fit(model, splits["train"], splits["dev"], folder, seed=seed, settings=settings)
        else:
            history = win_api.fit(model, splits["train"], splits["dev"], folder,
                architecture=VARIANTS[variant]["architecture"], seed=seed, settings=settings)
    write_json(folder / "history.json", history)
    measured = dict(variant=variant, seed=seed, directory=str(folder), parameters=count,
        best_epoch=min(history, key=lambda h: h["dev_log_loss"])["epoch"],
        epochs_completed=len(history) - 1, splits={}, test_used_during_training=False)
    for split, data in splits.items():
        z = predict(model, data, variant)
        save_predictions(folder, split, data, z)
        measured["splits"][split] = probability_metrics(z, data.score)
    # Existing model-specific checks exercise graph permutation, team reversal,
    # padding and reload; new input partitioning does not change their meaning.
    if VARIANTS[variant]["architecture"] != "set":
        checks = win_api.invariances(model, splits["dev"], VARIANTS[variant]["architecture"], folder / "best.pt")
    else:
        from whole_game.models.set_attention_minutes_experiment import invariances
        checks = invariances(model, splits["dev"], folder / "best.pt")
    write_json(folder / "invariance_checks.json", checks)
    write_json(folder / "metrics.json", measured)
    print(f"Finished {variant} seed{seed}: best epoch {measured['best_epoch']}, dev BCE {measured['splits']['dev']['log_loss']:.6f}", flush=True)
    return measured


def fit_logistic(x, margin, penalty=.001):
    """Fixed-penalty train-only linear BCE baseline; home bias is unpenalized."""
    design = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    target = torch.as_tensor(np.asarray(margin) > 0, dtype=torch.float64)
    coefficient = nn.Parameter(torch.zeros(design.shape[1], dtype=torch.float64))
    fraction = float(target.mean())
    intercept = nn.Parameter(torch.tensor(np.log(fraction / (1 - fraction)), dtype=torch.float64))
    optimizer = torch.optim.LBFGS([coefficient, intercept], max_iter=500, tolerance_grad=1e-9,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        objective = F.binary_cross_entropy_with_logits(design @ coefficient + intercept, target)
        objective = objective + .5 * penalty * coefficient.square().sum()
        objective.backward()
        return objective
    optimizer.step(closure)
    closure()
    gradient = max(float(coefficient.grad.abs().max()), float(intercept.grad.abs()))
    if not np.isfinite(gradient) or gradient > 1e-5:
        raise ValueError(f"Linear BCE optimization has not converged: gradient {gradient}")
    return coefficient.detach().numpy().copy(), float(intercept.detach()), gradient


def fit_baselines(data_dir, folder, seed, smoke=False):
    configure_runtime("cpu", seed, SETTINGS["threads"])
    folder = Path(folder)
    data = {s: load_split(data_dir, s, (128 if s == "train" else 64) if smoke else None) for s in ("train", "dev")}
    disjoint(data)
    x = margin_api.roster_difference(data["train"])
    ridge = fit_ridge(x, data["train"].score, np.ones(len(x)), .1, intercept=True)
    weight, bias, gradient = fit_logistic(x, data["train"].score)
    fraction = float(np.mean(data["train"].score > 0))
    rows = []
    for variant, parameters in (("ridge", ridge), ("logistic", (weight, bias))):
        path = folder / f"{variant}_seed{seed}"; path.mkdir(parents=True, exist_ok=False)
        np.savez(path / "best.npz", coefficient=parameters[0], intercept=parameters[1])
        write_json(path / "config.json", dict(variant=variant, seed=seed, data_dir=str(data_dir),
            penalty=.1 if variant == "ridge" else .001, objective="squared_margin" if variant == "ridge" else "BCE",
            unpenalized_intercept=True, fit_partition="train", training_home_win_fraction=fraction,
            optimizer_max_gradient=gradient if variant == "logistic" else None, test_used_during_training=False))
        row = dict(variant=variant, seed=seed, directory=str(path), parameters=508,
                   best_epoch=None, epochs_completed=None, splits={})
        for split, values in data.items():
            p = margin_api.roster_difference(values) @ parameters[0] + parameters[1]
            save_predictions(path, split, values, p, margins=variant == "ridge")
            row["splits"][split] = baseline_metrics(variant, p, values.score, float(data["train"].score.mean()))
        write_json(path / "metrics.json", row)
        rows.append(row)
    return rows


def baseline_metrics(variant, prediction, target, mean):
    if variant == "logistic":
        return probability_metrics(prediction, target)
    return {**classification(target, prediction), **margin_api.metrics(prediction, target, mean)}


def freeze(output, rows):
    files = {}
    for row in rows:
        path = Path(row["directory"])
        names = ("config.json", "metrics.json", "train_predictions.npz", "dev_predictions.npz")
        names += ("best.pt", "history.json", "invariance_checks.json") if row["variant"] in VARIANTS else ("best.npz",)
        files.update({str(path / name): file_hash(path / name) for name in names})
    write_json(Path(output) / "frozen_models.json", dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        runs=len(rows), files_sha256=files, test_inference_started=False))


def check_frozen(output):
    for path, expected in read(Path(output) / "frozen_models.json")["files_sha256"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Frozen model artifact changed: {path}")


def summarize(rows, seeds, smoke=False, split_counts=None):
    groups = []
    labels = {"ridge": "Linear additive, ridge", "logistic": "Linear additive, BCE"}
    labels.update({k: v["label"] for k, v in VARIANTS.items()})
    for variant in labels:
        selected = [r for r in rows if r["variant"] == variant]
        if len(selected) != len(seeds) or {r["seed"] for r in selected} != set(seeds):
            raise ValueError("Missing or duplicate model/split run")
        values = {}
        for split in ("train", "dev", "test"):
            for metric in ("accuracy", "log_loss", "brier_score", "rmse", "mse", "roc_auc"):
                entries = [r["splits"].get(split, {}).get(metric) for r in selected]
                if all(v is not None for v in entries):
                    values[f"{split}_{metric}"] = entries
        groups.append(dict(variant=variant, label=labels[variant], parameters=selected[0]["parameters"],
            means={k: float(np.mean(v)) for k, v in values.items()},
            sample_sd={k: float(np.std(v, ddof=1)) if len(v) > 1 else 0. for k, v in values.items()}))
    return dict(seeds=list(seeds), split_counts=split_counts or dict(train=2743, dev=582, test=589), settings=SETTINGS,
        groups=groups, per_run=rows, smoke_test_only=smoke, test_evaluated=not smoke,
        analysis="Retrospective same-season final profiles and actual game minutes/co-play",
        split_method="Uniform game permutation, fixed original partition counts; independently seeded 42/43/44",
        uncertainty="Split seeds also set initialization/minibatch RNG; SD includes split and fitting variation")


def run(data_dir=ROOT / "data", output=ROOT / "outputs", seeds=(42, 43, 44), workers=3, smoke=False, resume=False,
        *, expected_cohort_size=3914, make_report=True, extra_source_files=()):
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if (output == ROOT or not output.is_relative_to(ROOT) or output == data_dir
            or output.is_relative_to(data_dir) or data_dir.is_relative_to(output)):
        raise ValueError("Keep isolated outputs under this experiment, separate from prepared inputs")
    if len(set(seeds)) != len(seeds) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Require distinct uint32 split seeds")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Use a new output folder or --resume")
    output.mkdir(parents=True, exist_ok=True)
    split_counts = None
    for seed in seeds:
        prepared = read(data_dir / f"seed_{seed}" / "config.json")
        if prepared["seed"] != seed or prepared["source_cohort_size"] != expected_cohort_size:
            raise ValueError("Prepared split seed or source cohort differs")
        counts = read(data_dir / f"seed_{seed}" / "split_manifest.json")["split_game_counts"]
        if (set(counts) != {"train", "dev", "test"}
                or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in counts.values())
                or sum(counts.values()) != expected_cohort_size or (split_counts is not None and counts != split_counts)):
            raise ValueError("Prepared split counts differ across seeds or from the expected cohort")
        split_counts = counts
        for path, expected in prepared["source_sha256"].items():
            if file_hash(Path(path)) != expected:
                raise ValueError(f"Prepared source changed: {path}")
        for name, expected in prepared["output_sha256"].items():
            if file_hash(data_dir / f"seed_{seed}" / name) != expected:
                raise ValueError(f"Prepared split artifact changed: {name}")
    sources = {str(ROOT / n): file_hash(ROOT / n) for n in SOURCE_FILES}
    sources.update({str(REPOSITORY_ROOT / n): file_hash(REPOSITORY_ROOT / n) for n in OLD_SOURCES})
    sources.update({str(Path(path).resolve()): file_hash(Path(path)) for path in extra_source_files})
    data_hashes = {str(p): file_hash(p) for seed in seeds for p in (data_dir / f"seed_{seed}").iterdir() if p.is_file()}
    plan = dict(seeds=list(seeds), settings=SETTINGS, variants=VARIANTS,
        data_dir=str(data_dir), output_dir=str(output), smoke=smoke, source_hashes=sources, input_hashes=data_hashes)
    marker = output / "experiment_manifest.json"
    if marker.exists() and read(marker) != plan:
        raise ValueError("Resume source, input or settings differ")
    write_json(marker, plan)
    completed = []
    tasks = []
    for seed in seeds:
        for variant in VARIANTS:
            folder = output / f"{variant}_seed{seed}"
            if resume and (folder / "metrics.json").exists():
                completed.append(read(folder / "metrics.json"))
            elif folder.exists():
                raise ValueError(f"Incomplete fit requires a fresh output directory: {folder}")
            else:
                tasks.append((seed, variant, str(data_dir / f"seed_{seed}"), str(folder), smoke))
    # One process per active fit limits BLAS/PyTorch threads and shares no RNG.
    if workers == 1:
        for task in tasks:
            completed.append(fit_one(task))
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(fit_one, task) for task in tasks]
            for future in as_completed(futures):
                completed.append(future.result())
    for seed in seeds:
        paths = [output / f"{v}_seed{seed}" / "metrics.json" for v in ("ridge", "logistic")]
        if resume and all(p.exists() for p in paths):
            completed.extend(read(p) for p in paths)
        else:
            completed.extend(fit_baselines(data_dir / f"seed_{seed}", output, seed, smoke))
    completed.sort(key=lambda r: (r["variant"], r["seed"]))
    if not smoke:
        freeze(output, completed)
        check_frozen(output)
        for seed in seeds:
            directory = data_dir / f"seed_{seed}"
            splits = {s: load_split(directory, s) for s in ("train", "dev", "test")}
            disjoint(splits)
            if sum(map(len, splits.values())) != expected_cohort_size:
                raise ValueError("Cohort coverage changed")
            data = splits["test"]
            for row in (r for r in completed if r["seed"] == seed):
                configure_runtime("cpu", seed, SETTINGS["threads"])
                variant, folder = row["variant"], Path(row["directory"])
                if variant in VARIANTS:
                    p = predict(restore(variant, folder / "best.pt"), data, variant)
                    measured = probability_metrics(p, data.score)
                else:
                    with np.load(folder / "best.npz", allow_pickle=False) as archive:
                        p = margin_api.roster_difference(data) @ archive["coefficient"] + archive["intercept"]
                    measured = baseline_metrics(variant, p, data.score, float(splits["train"].score.mean()))
                save_predictions(folder, "test", data, p, margins=variant == "ridge")
                write_json(folder / "test_metrics.json", dict(evaluated_utc=datetime.now(timezone.utc).isoformat(), **measured))
                row["splits"]["test"] = measured
        check_frozen(output)
    for path, expected in {**sources, **data_hashes}.items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Source or input changed during experiment: {path}")
    report = summarize(completed, seeds, smoke, split_counts=split_counts)
    write_json(output / "summary.json", report)
    if not smoke and make_report:
        from .report import write_report
        write_report(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 3:
        parser.error("Use one to three workers")
    if args.smoke and args.output_dir.resolve() == (ROOT / "outputs").resolve():
        parser.error("Use a separate --output-dir for smoke fits")
    from .prepare import prepare_all
    missing = tuple(s for s in args.seeds if not (args.data_dir / f"seed_{s}").exists())
    if missing:
        prepare_all(args.data_dir, seeds=missing)
    run(args.data_dir, args.output_dir, tuple(args.seeds), args.workers, args.smoke, args.resume)


if __name__ == "__main__":
    main()
