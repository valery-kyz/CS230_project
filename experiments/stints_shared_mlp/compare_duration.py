"""Compare retraining after a duration cutoff on identical retained cohorts.

The old models' saved predictions are restricted to exactly the retained
dev/test identities before any errors or accuracies are compared. No model is
trained, no checkpoint is selected on test, and no source artifacts are edited.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import point_metrics


LOSSES = ("duration_huber", "poisson", "negative_binomial")
LABELS = dict(duration_huber="Duration Huber", poisson="Poisson", negative_binomial="Negative binomial")


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _policy(policy):
    if policy in {"random_stint_once", "random_stint_once_subset"}:
        return "random_stint_once"
    return policy


def _policy_label(policy):
    return "Chronological" if policy == "chronological" else "Shuffled stints" if policy == "random_stint_once" else policy


def _identities(game_ids, stint_ids, count, name):
    games, stints = np.asarray(game_ids), np.asarray(stint_ids)
    _require(games.shape == stints.shape == (count,), f"{name}: identities must have one value per row")
    _require(games.dtype.kind in "US" and stints.dtype.kind in "US", f"{name}: require string identity arrays")
    keys = list(zip(games.astype(str), stints.astype(str)))
    _require(all(game.strip() and stint.strip() for game, stint in keys), f"{name}: empty identity")
    _require(len(set(keys)) == count, f"{name}: duplicate game/stint identities")
    return keys


def _load_predictions(directory, partition, config):
    path = directory / f"{partition}_predictions.npz"
    _require(path.is_file(), f"Missing saved predictions: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"prediction", "target", "minutes", "game_ids", "stint_ids"}
        _require(required <= set(archive.files), f"{path}: missing required prediction arrays")
        arrays = {name: archive[name] for name in required}
    target = np.asarray(arrays["target"], np.float64)
    prediction = np.asarray(arrays["prediction"], np.float64)
    _require(target.ndim == 2 and target.shape[1:] == (2,) and len(target) > 0,
             f"{path}: require nonempty (N, 2) point targets")
    _require(prediction.shape == target.shape and np.isfinite(prediction).all() and np.all(prediction >= 0),
             f"{path}: invalid point predictions")
    _require(np.isfinite(target).all() and np.all(target >= 0) and np.all(target == np.floor(target)),
             f"{path}: point targets must be nonnegative integer counts")
    minutes = np.asarray(arrays["minutes"], np.float64)
    _require(minutes.shape in {(len(target),), (len(target), 1)} and np.isfinite(minutes).all()
             and np.all(minutes > 0), f"{path}: invalid stint minutes")
    minutes = minutes.reshape(-1)
    keys = _identities(arrays["game_ids"], arrays["stint_ids"], len(target), str(path))
    seconds, source = minutes * 60., "saved prediction minutes"
    # Audits retain source precision, avoiding a float32 conversion deciding
    # whether a row just below the threshold is eligible.
    if config.get("data_dir"):
        audit_path = Path(config["data_dir"]) / f"{partition}_audit.parquet"
        _require(audit_path.is_file(), f"Configured source audit is missing: {audit_path}")
        audit = pd.read_parquet(audit_path, columns=["game_id", "stint_id", "duration_seconds"])
        audit_keys = _identities(audit.game_id.to_numpy(dtype=str), audit.stint_id.to_numpy(dtype=str),
                                 len(audit), str(audit_path))
        _require(set(audit_keys) == set(keys), f"{path}: prediction identities disagree with source audit")
        audit_seconds = audit.duration_seconds.to_numpy(np.float64)
        _require(np.isfinite(audit_seconds).all() and np.all(audit_seconds > 0),
                 f"{audit_path}: source durations must be positive and finite")
        lookup = dict(zip(audit_keys, audit_seconds))
        seconds = np.asarray([lookup[key] for key in keys], np.float64)
        _require(np.allclose(seconds / 60., minutes, rtol=1e-6, atol=1e-7),
                 f"{path}: saved minutes disagree with source audit duration")
        source = str(audit_path)
    return dict(target=target, prediction=prediction, minutes=minutes, seconds=seconds,
                keys=keys, duration_source=source)


def _baseline(config, minutes, name):
    rates = np.asarray(config.get("baseline_rates_per_minute"), np.float64)
    _require(rates.shape == (2,) and np.isfinite(rates).all() and np.all(rates >= 0),
             f"{name}: require two finite nonnegative training baseline rates")
    return minutes[:, None] * rates[None, :]


def _compare(directory, reference, partition, config, reference_config, minimum):
    new = _load_predictions(directory, partition, config)
    old = _load_predictions(reference, partition, reference_config)
    _require(np.all(new["seconds"] >= minimum), f"{directory}/{partition}: retained row is below duration cutoff")
    eligible = {key for key, seconds in zip(old["keys"], old["seconds"]) if seconds >= minimum}
    _require(set(new["keys"]) == eligible,
             f"{directory}/{partition}: new cohort must exactly equal all eligible reference identities")
    lookup = {key: index for index, key in enumerate(old["keys"])}
    index = np.asarray([lookup[key] for key in new["keys"]], np.int64)
    _require(np.array_equal(old["target"][index], new["target"]),
             f"{directory}/{partition}: matched identities have different point targets")
    _require(np.allclose(old["seconds"][index], new["seconds"], rtol=1e-6, atol=1e-5),
             f"{directory}/{partition}: matched identities have different source durations")
    target = new["target"]
    before = point_metrics(target, old["prediction"][index])
    after = point_metrics(target, new["prediction"])
    baseline = point_metrics(target, _baseline(config, new["minutes"], str(directory)))
    result = dict(
        partition=partition, examples=len(target), non_tied_examples=after["non_tied_examples"],
        tied_examples=after["tied_examples"], before=before, retrained=after,
        constant_rate_baseline=baseline,
        joint_mse_change=after["joint_mse"] - before["joint_mse"],
        reference_source_examples=len(old["target"]),
        reference_excluded_examples=len(old["target"]) - len(target),
        matched_identity_count=len(index),
        duration_sources=dict(reference=old["duration_source"], retrained=new["duration_source"]),
    )
    if reference_config.get("baseline_rates_per_minute") is not None:
        result["reference_constant_rate_baseline"] = point_metrics(
            target, _baseline(reference_config, new["minutes"], str(reference)))
    return result, new


def _percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def _markdown(summary):
    minimum = summary["min_stint_seconds"]
    lines = [f"# Retraining after excluding stints shorter than {minimum:g} seconds", "",
             "This is an end-to-end comparison of training cohorts. Both models retain learned player embeddings; this is not an embedding ablation.", "",
             "For every row below, the original all-stint model is rescored on **exactly the same retained dev/test stints** as the retrained model. Identities, point labels, and durations are checked before scoring. Raw RMSE from the full all-stint cohort is not a valid before/after comparison.", "",
             "Loss-family selection uses **retrained dev joint MSE only**. Test scores describe frozen models and never select the winner. Joint MSE is the mean of home, away, and home-minus-away point MSE.", "",
             "## Dev-selected retrained models", "",
             "| Split policy | Seed | Selected loss | Dev joint MSE |", "| --- | ---: | --- | ---: |"]
    for winner in summary["winners"]:
        lines.append(f"| {_policy_label(winner['split_policy'])} | {winner['seed']} | {LABELS[winner['loss_name']]} | {winner['dev_joint_mse']:.4f} |")
    for partition in ("dev", "test"):
        comparisons = [row for row in summary["comparisons"] if row["partition"] == partition]
        if not comparisons:
            if partition == "test":
                lines += ["", "Test evaluation is pending; no test result was inferred."]
            continue
        lines += ["", f"## {partition.capitalize()}: identical retained cohorts", ""]
        for group in dict.fromkeys((row["split_policy"], row["seed"]) for row in comparisons):
            selected = [row for row in comparisons if (row["split_policy"], row["seed"]) == group]
            sample = selected[0]
            lines += [f"### {_policy_label(group[0])}, seed {group[1]}", "",
                      f"Retained stints: **{sample['examples']:,}**; non-tied: **{sample['non_tied_examples']:,}**; tied: **{sample['tied_examples']:,}**. Actual ties are excluded from direction accuracy only and remain in regression metrics.", "",
                      "| Loss | Joint MSE before | Joint MSE retrained | Diff RMSE before | Diff RMSE retrained | Accuracy before | Accuracy retrained | Rate baseline accuracy |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for row in selected:
                before, after, baseline = row["before"], row["retrained"], row["constant_rate_baseline"]
                lines.append(f"| {LABELS[row['loss_name']]} | {before['joint_mse']:.4f} | {after['joint_mse']:.4f} | {before['diff']['rmse']:.4f} | {after['diff']['rmse']:.4f} | {_percent(before['non_tied_direction_accuracy'])} | {_percent(after['non_tied_direction_accuracy'])} | {_percent(baseline['non_tied_direction_accuracy'])} |")
        if len(comparisons) < summary["run_count"]:
            lines += ["", f"{partition.capitalize()} comparison is available for {len(comparisons)} of {summary['run_count']} completed retrained runs."]
    seeds = {row["seed"] for row in summary["comparisons"]}
    lines += ["", "## Interpretation", "",
              f"- The cutoff is inclusive: retain source duration **≥ {minimum:g} seconds**. Existing split membership is preserved; the original model is evaluated on every eligible reference row, not a selected subset.",
              "- Direction accuracy compares the exact sign of predicted home-minus-away points with the sign of the actual difference on non-tied stints. A predicted zero difference is incorrect for an actual non-tie.",
              "- The reported rate baseline uses the retained training cohort's total home/away points divided by total minutes, then multiplies those fixed rates by each evaluation stint's duration.",
              "- Retained-cohort preprocessing and player vocabulary are refitted using retained training rows. This comparison measures the combined effect of excluding short training stints and refitting that pipeline; it does not isolate embeddings.",
              "- Features remain same-season final statistics, so both policies are retrospective evaluations. Shuffled stints can share games across partitions.",
              "- Filtering changes the evaluation population and can increase point RMSE simply because retained stints are longer. Only the matched-cohort before/after columns isolate performance changes on the same population.",
              "- All three loss families retain the common duration-aware Huber margin auxiliary. Raw training objectives are not comparable across families.",
              "- " + ("This is a single-seed comparison; small differences may reflect initialization or sampling variability." if len(seeds) == 1 else "Multiple seeds are present; compare matched policies and seeds before aggregating."),
              "", "[Complete matched-cohort metrics](FILTER_COMPARISON.json)", ""]
    return "\n".join(lines)


def run(run_root, reference_root, min_stint_seconds=60):
    """Write an identity-aligned comparison without fitting or selecting on test."""
    minimum = min_stint_seconds
    _require(not isinstance(minimum, bool) and isinstance(minimum, (int, float))
             and math.isfinite(minimum) and minimum > 0, "min_stint_seconds must be positive and finite")
    root, reference_root = Path(run_root).resolve(), Path(reference_root).resolve()
    _require(root.is_dir() and reference_root.is_dir(), "Run and reference roots must both exist")
    _require(root != reference_root, "Retrained and reference roots must differ")
    comparisons, completed, cohorts = [], [], {}
    for path in sorted(root.rglob("metrics.json")):
        directory = path.parent
        if not (directory / "config.json").is_file():
            continue
        config, saved = _read(directory / "config.json"), _read(path)
        loss = config.get("loss_name")
        if loss not in LOSSES:
            continue
        _require("dev" in saved, f"{directory}: dev-selected training must be complete")
        relative = directory.relative_to(root)
        reference = reference_root / relative
        _require((reference / "config.json").is_file(), f"Reference run is missing: {reference}")
        reference_config = _read(reference / "config.json")
        policy = _policy(config.get("split_policy", "chronological"))
        _require(_policy(reference_config.get("split_policy", "chronological")) == policy,
                 f"{relative}: old and new split policies disagree")
        _require(reference_config.get("loss_name") == loss, f"{relative}: old and new loss families disagree")
        _require(reference_config.get("seed") == config.get("seed"), f"{relative}: old and new seeds disagree")
        for field in ("model_config", "loss_config"):
            if field in config and field in reference_config:
                _require(config[field] == reference_config[field], f"{relative}: old and new {field} disagree")
        for partition in ("dev", "test"):
            if partition not in saved:
                continue
            result, cohort = _compare(directory, reference, partition, config, reference_config, minimum)
            identity = (policy, config.get("seed"), partition)
            reference_cohort = cohorts.setdefault(identity, cohort)
            if reference_cohort is not cohort:
                previous = dict(zip(reference_cohort["keys"], range(len(reference_cohort["keys"]))))
                _require(set(previous) == set(cohort["keys"]), f"{identity}: loss families use different retained identities")
                order = [previous[key] for key in cohort["keys"]]
                _require(np.array_equal(reference_cohort["target"][order], cohort["target"]),
                         f"{identity}: loss families use different point labels")
                _require(np.allclose(reference_cohort["seconds"][order], cohort["seconds"], rtol=1e-6, atol=1e-5),
                         f"{identity}: loss families use different source durations")
            result.update(run=str(relative), reference_run=str(reference), retrained_run=str(directory),
                          split_policy=policy, retained_split_policy=config.get("split_policy", "chronological"),
                          loss_name=loss, seed=config.get("seed"))
            comparisons.append(result)
        completed.append(str(relative))
    _require(comparisons, f"No completed scoring runs found under {root}")
    comparisons.sort(key=lambda row: (row["partition"] != "dev", row["split_policy"] != "chronological",
                                     row["split_policy"], str(row["seed"]), LOSSES.index(row["loss_name"])))
    groups = {}
    for row in comparisons:
        if row["partition"] == "dev":
            groups.setdefault((row["split_policy"], row["seed"]), []).append(row)
    winners = []
    for (policy, seed), rows in groups.items():
        best = min(rows, key=lambda row: (row["retrained"]["joint_mse"], LOSSES.index(row["loss_name"])))
        winners.append(dict(split_policy=policy, seed=seed, loss_name=best["loss_name"], run=best["run"],
                            dev_joint_mse=best["retrained"]["joint_mse"]))
    summary = dict(min_stint_seconds=float(minimum), run_count=len(completed),
                   comparison_count=len(comparisons), test_comparison_count=sum(row["partition"] == "test" for row in comparisons),
                   selection_metric="dev_joint_mse", identical_retained_cohort_required=True,
                   run_root=str(root), reference_root=str(reference_root), winners=winners, comparisons=comparisons,
                   results=str(root / "FILTER_COMPARISON.md"), json=str(root / "FILTER_COMPARISON.json"))
    (root / "FILTER_COMPARISON.md").write_text(_markdown(summary))
    (root / "FILTER_COMPARISON.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--min-stint-seconds", type=float, default=60)
    args = parser.parse_args()
    result = run(args.run_root, args.reference_root, args.min_stint_seconds)
    print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
