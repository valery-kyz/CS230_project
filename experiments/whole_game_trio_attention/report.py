"""Replay matched whole-game trio-attention predictions and compare results."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.whole_game_training_seasons.pooling_report import (
    MARGIN_TOLERANCE,
    check_alignment,
    load_predictions,
)
from experiments.whole_game_training_seasons.report import clustered_intervals, read_json
from experiments.whole_game_training_seasons.ridge_overlap_report import score_predictions
from experiments.whole_game_training_seasons.ridge_residual_report import score_metrics


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"
PROTOCOLS = {"shuffled": (42, 43, 44), "chronological": (42,)}
MODELS = {
    "ridge_pairwise": "Ridge + pairwise attention",
    "trio_uniform": "Baseline + trios, uniform prior",
    "trio_seconds": "Baseline + trios, seconds prior",
}
NEURAL_ARMS = tuple(MODELS)[1:]
COMPARISONS = (
    ("trio_uniform", "ridge_pairwise"),
    ("trio_seconds", "ridge_pairwise"),
    ("trio_seconds", "trio_uniform"),
)
LABELS = {"shuffled": "Shuffled whole games", "chronological": "Chronological"}
METRIC_COLUMNS = ("accuracy", "accuracy_with_near_misses", "margin_mae", "log_loss")


def _split_predictions(folder, split):
    context, first = load_predictions(folder, split, "ridge_pairwise")
    path = folder / f"{split}_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        scores = {name: np.asarray(archive[name], dtype=np.float64) for name in NEURAL_ARMS}
    if any(score.shape != first.shape or not np.isfinite(score).all() for score in scores.values()):
        raise ValueError(f"Invalid trio logits in {path}")
    return context, {"ridge_pairwise": first, **scores}


def _rows(dev_score, dev_margin, score, margin):
    scale, metrics = score_predictions(dev_score, dev_margin, score, margin)
    bce = np.logaddexp(0.0, score) - (margin > 0) * score
    return scale, np.column_stack((metrics, bce))


def _fit_history(fit, folder):
    histories = fit["histories"]
    epochs = fit.get("selected_epochs", fit.get("best_epochs"))
    if not isinstance(epochs, dict):
        raise ValueError(f"Missing selected epochs in {folder}/fit.json")
    for arm in NEURAL_ARMS:
        records = histories[arm]
        tracked = [row["epoch"] for row in records]
        if (not tracked or tracked != sorted(set(tracked)) or epochs[arm] not in tracked
                or any(not np.isfinite(row[key]) for row in records
                       for key in ("train_log_loss", "dev_log_loss"))):
            raise ValueError(f"Invalid loss history or selected epoch for {arm} in {folder}")
        trained = [row for row in records if row["epoch"] > 0]
        if not trained or min(trained, key=lambda row: row["dev_log_loss"])["epoch"] != epochs[arm]:
            raise ValueError(f"Selected epoch is not the best trained development epoch for {arm} in {folder}")
    return histories, epochs


def _prepared_context(data_dir, split):
    columns = ["game_id", "source_cohort_index", "home_points", "away_points", "array_index"]
    audit = pd.read_parquet(data_dir / f"{split}_audit.parquet", columns=columns)
    indices = np.load(data_dir / f"{split}_source_indices.npy", allow_pickle=False)
    np.testing.assert_array_equal(audit.array_index, np.arange(len(audit)), err_msg=f"Wrong {split} audit row order")
    np.testing.assert_array_equal(audit.source_cohort_index, indices, err_msg=f"Wrong {split} source index")
    return audit.game_id.astype(str).to_numpy(), indices, (audit.home_points - audit.away_points).to_numpy()


def _check_inputs(fit, predictions, folder):
    data_dir = Path(fit["data_dir"]) if "data_dir" in fit else None
    reference_dir = Path(fit["reference_dir"]) if "reference_dir" in fit else None
    expected = {}
    if data_dir is not None:
        expected = {name: _prepared_context(data_dir, name) for name in ("train", "dev", "test")}
        if any(np.intersect1d(expected["train"][i], expected[split][i]).size
               for split in ("dev", "test") for i in (0, 1)):
            raise ValueError(f"Training games overlap development or test in {folder}")
    if counts := fit.get("split_game_counts"):
        actual = {name: len(context[0]) for name, (context, _) in predictions.items()}
        if expected:
            actual["train"] = len(expected["train"][0])
        if any(counts.get(name) != count for name, count in actual.items()):
            raise ValueError(f"Prediction split counts differ from {folder}/fit.json")
    for name, (context, logits) in predictions.items():
        if expected:
            check_alignment(expected[name], context, f"prepared {folder}/{name}")
        if reference_dir is not None:
            frozen_context, frozen = load_predictions(reference_dir, name, "logits")
            check_alignment(frozen_context, context, f"frozen baseline {folder}/{name}")
            np.testing.assert_allclose(frozen, logits["ridge_pairwise"], rtol=1e-7, atol=1e-7,
                                       err_msg=f"Frozen baseline scores differ in {folder}/{name}")


def _load_seed(folder, protocol, seed):
    fit = read_json(folder / "fit.json")
    if fit.get("test_used_during_training") or fit.get("seed", seed) != seed or fit.get("protocol", protocol) != protocol:
        raise ValueError(f"Unexpected split or fit configuration in {folder}")
    histories, epochs = _fit_history(fit, folder)
    predictions = {name: _split_predictions(folder, name) for name in ("dev", "test")}
    _check_inputs(fit, predictions, folder)
    (dev_ids, dev_index, dev_margin), dev = predictions["dev"]
    (test_ids, test_index, test_margin), test = predictions["test"]
    if np.intersect1d(dev_ids, test_ids).size or np.intersect1d(dev_index, test_index).size:
        raise ValueError(f"Development and test games overlap in {folder}")
    dev_rows = {}
    test_rows = {}
    scales = {}
    for arm in MODELS:
        _, dev_rows[arm] = _rows(dev[arm], dev_margin, dev[arm], dev_margin)
        scales[arm], test_rows[arm] = _rows(dev[arm], dev_margin, test[arm], test_margin)
    for arm in NEURAL_ARMS:
        selected = next(row for row in histories[arm] if row["epoch"] == epochs[arm])
        if not np.isclose(selected["dev_log_loss"], dev_rows[arm][:, 3].mean(), rtol=1e-7, atol=1e-8):
            raise ValueError(f"Selected development loss disagrees with saved predictions for {arm} in {folder}")
    metadata = {key: value for key, value in fit.items() if key not in {"histories", "selected_epochs", "best_epochs"}}
    details = dict(
        seed=seed, metadata=metadata, histories=histories, best_epochs=epochs,
        dev_games=len(dev_ids), test_games=len(test_ids),
        dev={arm: score_metrics(rows) for arm, rows in dev_rows.items()},
        test={arm: dict(score_metrics(rows), margin_scale=scales[arm]) for arm, rows in test_rows.items()},
    )
    return details, dev_rows, test_rows, test_ids, test_index, test_margin


def _compare(ids, current, baseline):
    delta = current - baseline
    performance = clustered_intervals(ids, delta[:, (0, 3)])
    margin = clustered_intervals(ids, delta[:, (1, 2)])
    performance["intervals"].update(zip(METRIC_COLUMNS[1:3], margin["intervals"].values()))
    return dict(difference=dict(zip(METRIC_COLUMNS, delta.mean(axis=0).tolist())), bootstrap=performance)


def _check_repeated_games(ids, indices, margins):
    order = np.argsort(ids)
    sorted_ids, source, score = ids[order], indices[order], margins[order]
    repeated = sorted_ids[1:] == sorted_ids[:-1]
    if np.any(source[1:][repeated] != source[:-1][repeated]) or np.any(score[1:][repeated] != score[:-1][repeated]):
        raise ValueError("Repeated test games disagree on source index or target margin")


def _protocol_results(output, protocol, seeds):
    runs = [_load_seed(output / protocol / f"seed_{seed}", protocol, seed) for seed in seeds]
    details, dev, test, games, index, margin = zip(*runs)
    test_ids = np.concatenate(games)
    _check_repeated_games(test_ids, np.concatenate(index), np.concatenate(margin))
    pooled_dev, pooled_test = (
        {arm: np.concatenate([rows[arm] for rows in split]) for arm in MODELS} for split in (dev, test)
    )
    return dict(
        seeds=seeds, test_predictions=len(test_ids), unique_test_games=len(np.unique(test_ids)),
        dev={arm: score_metrics(rows) for arm, rows in pooled_dev.items()},
        test={arm: score_metrics(rows) for arm, rows in pooled_test.items()},
        paired_test={f"{arm}_vs_{base}": _compare(test_ids, pooled_test[arm], pooled_test[base])
                     for arm, base in COMPARISONS},
        by_seed={row["seed"]: row for row in details},
    )


def _plot_loss(output, protocol, results):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = results["by_seed"].values()
    fig, axes = plt.subplots(len(records), 2, figsize=(8.5, 2.6 * len(records)), squeeze=False,
                             sharex="row", layout="constrained")
    for detail, (train_ax, dev_ax) in zip(records, axes):
        dev_ax.axhline(detail["dev"]["ridge_pairwise"]["log_loss"], color="0.45", linestyle="--",
                       label=MODELS["ridge_pairwise"])
        for ax, split in ((train_ax, "train"), (dev_ax, "dev")):
            ax.set_title(f"Seed {detail['seed']} · {'Training' if split == 'train' else 'Development'}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Winner log loss")
            key = f"{split}_log_loss"
            for arm in NEURAL_ARMS:
                rows = detail["histories"][arm]
                points = ax.plot([row["epoch"] for row in rows], [row[key] for row in rows], label=MODELS[arm])
                best = next(row for row in rows if row["epoch"] == detail["best_epochs"][arm])
                ax.scatter(best["epoch"], best[key], color=points[0].get_color(), s=18, zorder=3)
    axes[0, 1].legend(fontsize=7)
    filename = f"loss_{protocol}.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    return filename


def _format_difference(measured, name, factor=1.0, digits=4):
    value = measured["difference"][name] * factor
    lower, upper = (v * factor for v in measured["bootstrap"]["intervals"][name])
    return f"{value:+.{digits}f} [{lower:+.{digits}f}, {upper:+.{digits}f}]"


def markdown(result):
    lines = [
        "# Whole-game trio attention", "",
        "Both trio models add a learned correction to the same frozen ridge and pairwise-attention scores. "
        "For training games, the ridge component uses fits that held each game out and the pairwise-attention "
        "component uses the saved fit from training games. "
        "Both models learn attention over teammate trios observed on the court together. "
        "The uniform prior gives every supported trio the same starting weight. The seconds prior multiplies "
        "the learned attention weight by shared seconds before normalization. Development log loss selects the trained checkpoint. "
        "The inputs include season-end profiles and actual playing time, so this comparison describes completed games.", "",
        "| Split | Model | Dev log loss | Test log loss | Winner accuracy | With near misses | Margin MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for protocol, values in result["protocols"].items():
        for arm, label in MODELS.items():
            dev, test = values["dev"][arm], values["test"][arm]
            lines.append(f"| {LABELS[protocol]} | {label} | {dev['log_loss']:.4f} | {test['log_loss']:.4f} | "
                         f"{test['accuracy']:.2%} | {test['accuracy_with_near_misses']:.2%} | {test['margin_mae']:.2f} |")
    lines.extend([
        "", "Margin MAE is in points. A positive scale fitted on each run's development games converts logits to margins. "
        f"An incorrect winner earns near-miss credit if the margin error is at most {MARGIN_TOLERANCE} points. "
        "Shuffled metrics pool matched predictions from the three split seeds.", "",
        "## Paired test differences", "",
        "Intervals are 95% game-cluster bootstrap intervals, holding fitted models fixed. "
        "Repeated test appearances of the same game are resampled together. "
        "Higher accuracy and lower log loss and margin error favor the first model.", "",
        "| Split | Comparison | Accuracy (pp) | Log loss | Margin MAE (pts) |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for protocol, values in result["protocols"].items():
        for arm, base in COMPARISONS:
            measured = values["paired_test"][f"{arm}_vs_{base}"]
            accuracy = _format_difference(measured, "accuracy", factor=100, digits=2)
            loss = _format_difference(measured, "log_loss")
            error = _format_difference(measured, "margin_mae", digits=2)
            lines.append(f"| {LABELS[protocol]} | {MODELS[arm]} vs {MODELS[base]} | {accuracy} | {loss} | {error} |")
    lines.extend(["", "## Selected checkpoints", "",
                  "The curves mark the best trained epoch by development log loss. Epoch zero shows the frozen baseline.", "",
                  "| Split | Seed | Dev games | Test games | Uniform epoch | Seconds-weighted epoch |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for protocol, values in result["protocols"].items():
        for seed, info in values["by_seed"].items():
            epochs = info["best_epochs"]
            lines.append(f"| {LABELS[protocol]} | {seed} | {info['dev_games']:,} | {info['test_games']:,} | "
                         f"{epochs['trio_uniform']} | {epochs['trio_seconds']} |")
    for protocol, values in result["protocols"].items():
        lines.extend(["", f"{LABELS[protocol]} uses {values['test_predictions']:,} test predictions on "
                      f"{values['unique_test_games']:,} distinct games.", "",
                      f"![{LABELS[protocol]} learning curves]({values['loss_plot']})"])
    return "\n".join(lines) + "\n"


def write_report(output_dir=DEFAULT_OUTPUT, protocols=None):
    output = Path(output_dir)
    if protocols is None:
        protocols = PROTOCOLS
    elif not isinstance(protocols, Mapping):
        selected = (protocols,) if isinstance(protocols, str) else tuple(protocols)
        if any(name not in PROTOCOLS for name in selected):
            raise ValueError("Expected shuffled or chronological protocols")
        protocols = {name: PROTOCOLS[name] for name in selected}
    if not protocols or any(name not in PROTOCOLS or not seeds or len(set(seeds)) != len(seeds)
                            for name, seeds in protocols.items()):
        raise ValueError("Supply one or more known protocols with distinct seeds")
    measured = {name: _protocol_results(output, name, tuple(seeds)) for name, seeds in protocols.items()}
    for name, rows in measured.items():
        rows["loss_plot"] = _plot_loss(output, name, rows)
    result = dict(status="complete", near_miss_tolerance=MARGIN_TOLERANCE, protocols=measured)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(markdown(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), action="append")
    args = parser.parse_args()
    selected = None if args.protocol is None else {name: PROTOCOLS[name] for name in args.protocol}
    write_report(args.output_dir, selected)


if __name__ == "__main__":
    main()
