"""Fit and compare ridge and co-play with validation and test in the same season."""

import argparse
from fcntl import LOCK_EX, flock
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import load_feature_plan
from . import opening_asof_data, opening_forward_fit, opening_forward_ridge
from .opening_fold_data import SOURCE, write_data


ROOT = Path(__file__).resolve().parent / "artifacts/same_season"
FULL_HISTORY_ROOT = ROOT.with_name("same_season_full_history")
SEASON = "2025-26"
SEEDS = (42, 142, 242, 342, 442)


def panels(games, *, thirds=False, season=SEASON, full_history=False):
    regular = games.loc[games.season.eq(season) & games.season_type.eq("Regular Season")]
    cumulative = regular.groupby("game_date", sort=True).size().cumsum().iloc[:-1]
    blocks = 3 if thirds else 2
    validation_end = (blocks * cumulative - (blocks - 1) * len(regular)).abs().idxmin()
    season_training = regular.iloc[:0]
    if thirds:
        train_end = (blocks * cumulative - len(regular)).abs().idxmin()
        season_training = regular.loc[regular.game_date.le(train_end)]
    validation = regular.loc[regular.game_date.le(validation_end)].drop(season_training.index)
    test = regular.loc[regular.game_date.gt(validation_end)]
    history = games.loc[games.game_date.lt(regular.game_date.min())]
    if not full_history:
        # Preserve the original capped experiments for comparison.
        max_training_games = 10 * min(len(validation), len(test)) - len(regular)
        recent_days = history.groupby("game_date", sort=True).size().iloc[::-1].cumsum()
        training_start = recent_days.loc[recent_days.le(max_training_games)].index[-1]
        history = history.loc[history.game_date.ge(training_start)]
    training = pd.concat([history, season_training])
    return {"train": training, "validation": validation, "test": test}


def prepare(root=ROOT, *, thirds=False, season=SEASON, full_history=False):
    games = pd.read_parquet(SOURCE / "games.parquet").sort_values(["game_date", "game_id"])
    parts = panels(games.set_index("game_id", verify_integrity=True), thirds=thirds, season=season,
                   full_history=full_history)
    selected = pd.concat(parts.values(), verify_integrity=True)
    protocol = {name: {"count": len(part), "first_date": part.game_date.min(), "last_date": part.game_date.max()}
                for name, part in parts.items()}
    protocol.update(season=season, warmup_season=parts["train"].season.iloc[0],
                    source_manifest_sha256=opening_asof_data.fingerprint(SOURCE / "manifest.json"))
    train, validation, test = (protocol[name] for name in parts)
    if not train["last_date"] < validation["first_date"] <= validation["last_date"] < test["first_date"]:
        raise ValueError("Expected chronological, disjoint partitions")
    if not full_history and 10 * min(validation["count"], test["count"]) < len(selected):
        raise ValueError("Expected at least 10% each for validation and test")

    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    if source_manifest["acquisition_gaps"] or source_manifest.get("profile_timing", "opening") != "opening":
        raise ValueError("Expected the complete prior-season-profile source")
    strict_root = root / "strict"
    data_root = root / "asof"
    strict_dir = strict_root / season
    strict_dir.mkdir(parents=True, exist_ok=True)
    target = strict_dir / "data"
    with (strict_dir / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.exists():
            if json.loads((target / "manifest.json").read_text())["fold"] != protocol:
                raise ValueError(f"Existing split differs at {target}")
        else:
            with TemporaryDirectory(dir=strict_dir, prefix=".prepare-") as tmp:
                work = Path(tmp) / "data"
                work.mkdir()
                write_data(work, parts, selected, source_manifest, protocol)
                work.rename(target)
    print(json.dumps(protocol, indent=2), flush=True)
    plan = load_feature_plan()
    history = opening_asof_data.sources(source_manifest["profile_feature_descriptors"], plan)
    opening_asof_data.prepare(season, history, plan, strict_root=strict_root, output_root=data_root)
    opening_forward_ridge.fit(season, data_root=data_root, run_root=root / "fits",
                              warmup_season=protocol["warmup_season"])


def fit(seed, root=ROOT, *, season=SEASON, model="original"):
    if model == "standalone":
        from .opening_standalone_fit import train

        train(season, "asof", seed, data_root=root / "asof", run_root=root / "standalone")
        return
    run_root = root / "fits"
    ridge = json.loads((run_root / season / "ridge/result.json").read_text())
    opening_forward_fit.train(season, "forward", model, training_seed=seed, data_root=root / "asof",
                               run_root=run_root, warmup_season=ridge["warmup_season"])


def report(root=ROOT, *, thirds=False, season=SEASON, full_history=False):
    from nba_lineup_demo.inference import outcome
    from ..whole_game_training_seasons.ridge_overlap_report import score_predictions
    from .opening_original_ensemble_report import FIVE_RUNS, compare, score_members
    from .opening_preseason_report import ensemble_logit
    from .opening_tanh_report import paired_intervals

    data_root = root / "asof"
    run_root = root / "fits"
    data = data_root / season / "data"
    fit_dir = run_root / season
    ridge = json.loads((fit_dir / "ridge/result.json").read_text())
    games = pd.read_parquet(data / "games.parquet").sort_values("row")
    test = games.loc[games.partition.eq("test")].copy()
    test["margin"] = test.home_points - test.away_points
    panels = score_members(season, FIVE_RUNS, data_root=data_root, fit_root=run_root,
                           reference=test, warmup_season=ridge["warmup_season"])
    protocol = json.loads((data_root / season / "protocol.json").read_text())["partitions"]
    total = sum(part["count"] for part in protocol.values())
    models = {"ridge": "Ridge", 42: "Ridge + co-play, one fit (seed 42)", "five": "Ridge + co-play, five fits"}

    performance, scores = {}, {}
    for partition, (panel, members) in panels.items():
        performance[partition], _ = compare(members, panel["home_win"])
        member_logits = {seed: outputs["total_logit"] for seed, outputs in members.items()}
        scores[partition] = {"ridge": members[42]["base_logit"], 42: member_logits[42],
                             "five": ensemble_logit(member_logits, SEEDS)}

    validation_panel = panels["validation"][0]
    test_panel = panels["test"][0]
    predictions = test[["game_id", "game_date", "margin"]].rename(columns={"margin": "actual_margin"}).copy()
    near = {}
    for model, logits in scores["test"].items():
        scale, margin_results = score_predictions(scores["validation"][model], validation_panel["margin"],
                                                  logits, test_panel["margin"])
        np.testing.assert_array_equal(margin_results[:, 0], performance["test"][model][:, 0])
        near[model] = margin_results[:, 1]
        prefix = "single" if model == 42 else model
        _, probability, _ = outcome({"logit": logits})
        predictions[f"{prefix}_home_win_probability"] = probability
        predictions[f"{prefix}_predicted_margin"] = scale * logits

    season_label = season.replace("-", "–")
    split_description = (
        f"Training includes the first third of the {season_label} regular season. Validation uses the middle third and test uses the final third."
        if thirds else f"Validation and test use the earlier and later halves of the {season_label} regular season."
    )
    season_counts = games.loc[games.season.eq(season), "partition"].value_counts()
    season_total = int(season_counts.sum())
    training_description = ("Training includes all eligible earlier games." if full_history else
                            "Training includes the most recent earlier dates that leave at least 10% of all selected games in each holdout.")
    lines = ["# Same-season chronological comparison", "",
             f"{split_description} All games on a date stay together. "
             f"{training_description} "
             "Player profiles use the previous regular season and the established earlier-game fallback. Minutes and shared court time come from the completed games.",
             "", f"| Set | Dates | All games (share of split) | {season_label} games (share of season) |",
             "| --- | --- | ---: | ---: |"]
    for name, part in protocol.items():
        count = part["count"]
        season_count = season_counts.get(name, 0)
        lines.append(f"| {name.title()} | {part['first_date']} to {part['last_date']} | {count:,} ({count / total:.2%}) | "
                     f"{season_count:,} ({season_count / season_total:.2%}) |")
    training_games = protocol["train"]["count"]
    trained = ridge["hybrid_training_games"]
    lines.extend(["", f"Ridge used all {training_games:,} training games. The first {training_games - trained:,} games, "
                  f"from {ridge['warmup_season']}, warmed up ridge. "
                  f"Each co-play fit used the remaining {trained:,} games with ridge offsets generated from earlier dates. "
                  "Each fit restored its minimum-validation-loss checkpoint. The five-fit model averages the home-win probabilities equally. "
                  "The single fit is seed 42, chosen in advance.", "",
                  "| Model | Dev accuracy | Dev log loss | Test accuracy | Test near accuracy | Test log loss |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for model, label in models.items():
        dev, test_rows = performance["validation"][model], performance["test"][model]
        lines.append(f"| {label} | {dev[:, 0].mean():.2%} | {dev[:, 1].mean():.4f} | "
                     f"{test_rows[:, 0].mean():.2%} ({int(test_rows[:, 0].sum())}/{len(test_rows)}) | "
                     f"{near[model].mean():.2%} | {test_rows[:, 1].mean():.4f} |")

    lines.extend(["", "Near accuracy credits every correct pick and any wrong pick whose signed margin is within five points. "
                  "The conversion to points uses only validation games. The paired 95% intervals resample the same test games for each model "
                  "and hold the fitted weights fixed. Games in the evaluation season appeared in earlier project experiments.", "",
                  "| Test comparison | Accuracy change (pp) | Near change (pp) | Log-loss change |",
                  "| --- | ---: | ---: | ---: |"])
    test_results = performance["test"]
    for label, first, second in (("One fit vs. ridge", 42, "ridge"), ("Five fits vs. ridge", "five", "ridge"),
                                 ("Five fits vs. one fit", "five", 42)):
        difference = test_results[first] - test_results[second]
        delta = np.column_stack((100 * difference[:, 0], 100 * (near[first] - near[second]), difference[:, 1]))
        intervals = [f"{avg:+.{digits}f} [{lower:+.{digits}f}, {upper:+.{digits}f}]"
                     for (avg, lower, upper), digits in zip(paired_intervals([delta]), (2, 2, 4), strict=True)]
        lines.append(f"| {label} | " + " | ".join(intervals) + " |")

    lines.extend(["", "| Co-play seed | Selected epoch | Dev log loss | Test accuracy | Test log loss |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for seed, run in FIVE_RUNS.items():
        result = json.loads((fit_dir / run / "original/result.json").read_text())
        single = test_results[seed]
        lines.append(f"| {seed} | {result['selected_epoch']} | {performance['validation'][seed][:, 1].mean():.4f} | "
                     f"{single[:, 0].mean():.2%} | {single[:, 1].mean():.4f} |")
    command = ".venv/bin/python -m experiments.whole_game_capacity.same_season"
    if season != SEASON:
        command += f" --season {season}"
    if thirds:
        command += " --thirds"
    if full_history:
        command += " --full-history"
    lines.extend(["", "Epoch 0 is the initial checkpoint, where the attention correction is zero and the model returns the ridge probability.",
                  "", "## Reproduction", "", "```sh", "export PYTHONPATH=project_demo:.",
                  "export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1",
                  "export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
                  f"{command} prepare",
                  "for seed in 42 142 242 342 442; do",
                  f'  {command} fit --seed "$seed"',
                  "done", f"{command} report", "```", "",
                  f"Checkpoints, learning curves and per-game test predictions are in `artifacts/{root.name}/`.", ""])
    suffix = "" if season == SEASON else f"_{season}"
    predictions.to_parquet(root / f"predictions-test{suffix}.parquet", index=False)
    name = "SAME_SEASON_THIRDS" if thirds else "SAME_SEASON"
    if full_history:
        name = "SAME_SEASON_FULL_HISTORY"
    path = Path(__file__).with_name(f"{name}{suffix}.md")
    path.write_text("\n".join(lines))
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thirds", action="store_true", help="Include the first third of the season in training")
    parser.add_argument("--full-history", action="store_true", help="Keep all earlier eligible training games")
    parser.add_argument("--season", choices=opening_asof_data.HISTORICAL, default=SEASON)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Build the split and fit the chronological ridge baseline")
    fit_parser = commands.add_parser("fit", help="Train one co-play fit on the prepared games")
    fit_parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit_parser.add_argument("--model", choices=("original", "tanh_q", "standalone"), default="original")
    commands.add_parser("report", help="Compare the saved models on the matched holdouts")
    args = parser.parse_args()
    if args.full_history and not args.thirds:
        parser.error("--full-history requires --thirds")
    root = FULL_HISTORY_ROOT if args.full_history else (ROOT.with_name("same_season_thirds") if args.thirds else ROOT)
    if args.command == "prepare":
        prepare(root, thirds=args.thirds, season=args.season, full_history=args.full_history)
    elif args.command == "fit":
        fit(args.seed, root, season=args.season, model=args.model)
    else:
        report(root, thirds=args.thirds, season=args.season, full_history=args.full_history)


if __name__ == "__main__":
    main()
