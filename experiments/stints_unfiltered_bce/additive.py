"""Compare a nonlinear additive player baseline with the saved stint models.

One shared MLP maps each player's 507 features to a scalar. The logit is the
mean home score minus the mean away score plus a home bias. Player effects are
additive on the logit, with no teammate/opponent interaction terms or player IDs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import statistics

import numpy as np
import torch

from .additive_network import StintAdditive
from .train import ROOT, digest, evaluate_test, metrics, read_json, run, validate_config, write_json


def training_config(settings, seed):
    keys = ("model_config", "dropout", "l2", "epochs", "batch_size", "balanced_batches",
            "selection_interval", "learning_rate", "patience", "min_delta", "threads", "device")
    config = {key: settings[key] for key in keys}
    config.update(seed=seed, plot_title="No-context additive player-score MLP")
    validate_config(config)
    return config


def validate_settings(settings):
    if not settings["seeds"] or len(settings["seeds"]) != len(set(settings["seeds"])):
        raise ValueError("Require distinct split seeds")
    if isinstance(settings["workers"], bool) or not isinstance(settings["workers"], int) or settings["workers"] < 1:
        raise ValueError("workers must be a positive integer")
    for seed in settings["seeds"]:
        training_config(settings, seed)
    model = StintAdditive(**settings["model_config"], dropout=settings["dropout"])
    if sum(p.numel() for p in model.parameters()) != 34625:
        raise ValueError("Require the agreed 507→64→32→1 player scorer")


def train_one(data_dir, output, settings, seed, resume=False):
    destination = Path(output) / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "train.log").open("a") as stream, redirect_stdout(stream), redirect_stderr(stream):
        fit = run(Path(data_dir) / f"seed_{seed}", destination, training_config(settings, seed),
                  resume=True, model_class=StintAdditive)
    return dict(seed=seed, **fit)


def freeze_models(output, settings, records):
    if len(records) != len(settings["seeds"]) or {r["seed"] for r in records} != set(settings["seeds"]):
        raise ValueError("Every additive fit must finish before test evaluation")
    frozen = dict(settings=settings, test_evaluated_at_freeze=False,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256={str(seed): digest(Path(output) / f"seed_{seed}" / "best.pt") for seed in settings["seeds"]},
        dev_bce={str(r["seed"]): r["dev"]["model"]["bce"] for r in records})
    path = Path(output) / "frozen_models.json"
    if path.exists():
        previous = read_json(path)
        if any(previous[key] != frozen[key] for key in ("settings", "checkpoint_sha256", "dev_bce")):
            raise ValueError("Frozen additive fits changed")
        return previous
    write_json(path, frozen)
    return frozen


def prediction_metrics(logits, target):
    score = metrics(logits, target)
    probability = np.exp(-np.logaddexp(0., -np.asarray(logits, dtype=np.float64)))
    score["soft_target_mse"] = float(np.mean((probability-np.asarray(target, dtype=np.float64))**2))
    return score


def aggregate(scores):
    result = {}
    for key in ("bce", "decisive_accuracy", "soft_target_mse"):
        values = [score[key] for score in scores]
        result[f"test_{key}_mean"] = statistics.mean(values) if all(v is not None for v in values) else None
        result[f"test_{key}_std"] = (statistics.stdev(values) if len(values)>1 else 0.) if all(v is not None for v in values) else None
    return result


def load_predictions(directory):
    with np.load(Path(directory) / "test_predictions.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in ("row_indices", "target", "logit")}


def build_comparison(output, records, tests, reference_dir):
    output, reference_dir = Path(output), Path(reference_dir)
    settings = read_json(output / "config.json")
    seeds = settings["seeds"]
    selected_mlp = read_json(reference_dir / "test_summary.json")["configuration"]
    sources = [("Linear additive features", 508, reference_dir / "linear_baseline"),
        ("Additive player-score MLP", 34625, output),
        ("Pooled MLP", 44962, reference_dir / selected_mlp),
        ("Attention + mean pooling", 62050, reference_dir / "attention_pooling/mean"),
        ("Attention + PMA, batch 256", 95298, reference_dir / "attention_pooling/pma"),
        ("Attention + PMA, balanced 1024", 95298, reference_dir / "pma_batch_1024")]
    truth = {seed: load_predictions(output / f"seed_{seed}") for seed in seeds}
    hashes = {r["seed"]: r["metrics"]["input_sha256"] for r in tests}
    all_scores, comparison = {}, []
    for name, parameters, base in sources:
        scores = []
        for seed in seeds:
            directory = base / f"seed_{seed}"
            actual = load_predictions(directory)
            np.testing.assert_array_equal(actual["row_indices"], truth[seed]["row_indices"])
            np.testing.assert_array_equal(actual["target"], truth[seed]["target"])
            recorded = read_json(directory / "test_metrics.json")
            if recorded["input_sha256"] != hashes[seed]:
                raise ValueError(f"{name} does not use identical prepared data/splits")
            score = prediction_metrics(actual["logit"], actual["target"])
            if any(score[key] != recorded["model"][key] for key in metrics(actual["logit"], actual["target"])):
                raise ValueError(f"{name} saved metrics disagree with predictions")
            scores.append(score)
            all_scores[name, seed] = score
        comparison.append(dict(model=name, parameter_count=parameters, **aggregate(scores)))
    constants = []
    for seed in seeds:
        saved = torch.load(output / f"seed_{seed}" / "best.pt", weights_only=True, map_location="cpu")
        prior = saved["train_prior"]
        logits = np.full(len(truth[seed]["target"]), np.log(prior/(1-prior)))
        constants.append(prediction_metrics(logits, truth[seed]["target"]))
    comparison.append(dict(model="Constant training prior", parameter_count=1, **aggregate(constants)))
    paired = []
    for name, _, _ in sources:
        if name == "Additive player-score MLP":
            continue
        for seed in seeds:
            current, baseline = all_scores[name, seed], all_scores["Additive player-score MLP", seed]
            paired.append(dict(model=name, seed=seed, bce_difference=current["bce"]-baseline["bce"],
                accuracy_difference=(current["decisive_accuracy"]-baseline["decisive_accuracy"]
                    if current["decisive_accuracy"] is not None and baseline["decisive_accuracy"] is not None else None),
                soft_target_mse_difference=current["soft_target_mse"]-baseline["soft_target_mse"]))
    summary = dict(settings=settings, comparison=comparison, paired_against_additive=paired,
        runs=[dict(seed=r["seed"], parameter_count=34625, best_epoch=r["best_epoch"], last_epoch=r["last_epoch"],
            train=r["train"]["model"], dev=r["dev"]["model"], test=all_scores["Additive player-score MLP", r["seed"]])
            for r in records])
    write_json(output / "summary.json", summary)
    for filename, rows in (("comparison.csv", comparison), ("paired_differences.csv", paired)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Additive player baseline versus current stint models", "",
        "The new baseline assigns a scalar to each player using the same shared nonlinear function "
        "`f: 507 → 64 ReLU → 32 ReLU → 1` (final layer without bias). "
        "`logit = mean(f(home players)) − mean(f(away players)) + home_bias`. "
        "There are 34,625 parameters. Contributions are additive on the logit; "
        "a player's score does not depend on teammates or opponents. No player-ID features, context, "
        "attention, or team-level nonlinear scorer are used.", "",
        "The existing 508-parameter linear model is also additive, using `f(x)=wᵀx`. "
        "The new baseline allows nonlinear individual-player values while excluding interactions. "
        "Five-player mean scaling matches the existing lineup models; sums are functionally equivalent "
        "for fixed-size lineups but change regularization scaling.", "",
        "All source stints, 507 player features, saved train-only 3/97 preprocessing, soft win/tie/loss targets, "
        "and random 70/15/15 splits (42/43/44) are reused. Training uses Adam LR=0.001, L2=0.001 on "
        "matrix parameters, dropout=0, batch256, max100 epochs, patience12, and min_delta=0.0001. "
        "The lowest-dev-BCE checkpoint is kept, and all three models are frozen before test evaluation.", "",
        "## Matched test performance", "",
        "Means ± sample standard deviations across the three saved seeds. Accuracy covers decisive stints only; "
        "BCE and soft-target MSE include tied targets of 0.5. MSE is `mean((sigmoid(logit)−target)²)`, "
        "not standard binary-outcome Brier scoring. Every model's test row IDs, targets, and data hashes match.", "",
        "| Model | Parameters | Decisive accuracy | BCE | Soft-target MSE |",
        "|---|---:|---:|---:|---:|"]
    for row in comparison:
        accuracy = (f"{row['test_decisive_accuracy_mean']:.2%} ± {100*row['test_decisive_accuracy_std']:.2f} pp"
                    if row["test_decisive_accuracy_mean"] is not None else "N/A")
        lines.append(f"| {row['model']} | {row['parameter_count']:,} | {accuracy} | "
            f"{row['test_bce_mean']:.6f} ± {row['test_bce_std']:.6f} | "
            f"{row['test_soft_target_mse_mean']:.6f} ± {row['test_soft_target_mse_std']:.6f} |")
    lines.extend(["", "## Per-seed additive baseline", "",
        "| Seed | Selected epoch | Train BCE | Dev BCE | Test BCE | Test accuracy |",
        "|---|---:|---:|---:|---:|---:|"])
    for row in summary["runs"]:
        accuracy = row["test"]["decisive_accuracy"]
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        lines.append(f"| {row['seed']} | {row['best_epoch']} | {row['train']['bce']:.6f} | "
            f"{row['dev']['bce']:.6f} | {row['test']['bce']:.6f} | {accuracy_text} |")
    lines.extend(["", "This is a feature-based additive baseline, not one learned scalar per player ID. "
        "It addresses the question of whether current interaction models improve beyond nonlinear individual "
        "player contributions. Existing test sets were already used for previous reports, so these are matched "
        "diagnostic comparisons rather than a fresh independent holdout. Small gaps across three overlapping "
        "random splits do not establish the presence or absence of basketball interactions.", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summary


def run_experiment(data_dir, output, settings, *, resume=False, reference_dir=ROOT / "outputs"):
    validate_settings(settings)
    torch.set_num_threads(settings["threads"])
    data_dir, output = Path(data_dir).resolve(), Path(output).resolve()
    if data_dir == output or data_dir.is_relative_to(output) or output.is_relative_to(data_dir):
        raise ValueError("Keep additive output separate from prepared data")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Choose fresh additive output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != settings:
        raise ValueError("Existing additive settings differ")
    write_json(config_path, settings)
    records = []
    if settings["workers"] == 1:
        for seed in settings["seeds"]:
            records.append(train_one(data_dir, output, settings, seed, resume))
            write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(settings["seeds"]), test_evaluated=False))
    else:
        with ProcessPoolExecutor(max_workers=min(settings["workers"], len(settings["seeds"])),
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(train_one, data_dir, output, settings, seed, resume) for seed in settings["seeds"]]
            for future in as_completed(futures):
                result = future.result()
                records.append(result)
                print(f"Completed additive seed={result['seed']} best_epoch={result['best_epoch']} "
                      f"dev_BCE={result['dev']['model']['bce']:.6f}", flush=True)
                write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(settings["seeds"]), test_evaluated=False))
    records.sort(key=lambda r: settings["seeds"].index(r["seed"]))
    frozen = freeze_models(output, settings, records)
    tests = []
    for seed in settings["seeds"]:
        destination = output / f"seed_{seed}"
        if digest(destination / "best.pt") != frozen["checkpoint_sha256"][str(seed)]:
            raise ValueError("Frozen additive checkpoint changed")
        tests.append(dict(seed=seed, metrics=evaluate_test(data_dir / f"seed_{seed}", destination, model_class=StintAdditive)))
    summary = build_comparison(output, records, tests, reference_dir)
    write_json(output / "progress.json", dict(completed_runs=len(records), total_runs=len(records), test_evaluated=True))
    for row in summary["comparison"]:
        print(f"{row['model']}: test accuracy={row['test_decisive_accuracy_mean']:.2%}, "
              f"BCE={row['test_bce_mean']:.6f}, soft_MSE={row['test_soft_target_mse_mean']:.6f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/additive_player_baseline")
    parser.add_argument("--config", type=Path, default=ROOT / "additive_config.json")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.output_dir, read_json(args.config), resume=args.resume, reference_dir=args.reference_dir)


if __name__ == "__main__":
    main()
