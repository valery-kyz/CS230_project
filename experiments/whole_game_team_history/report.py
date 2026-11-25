"""Report matched pregame forecasts from the team-history experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.whole_game_identity_ablation.report import (
    SPLITS,
    _difference,
    _load_run,
    _mean_sd,
    _plot_loss,
    _summaries,
)
from experiments.whole_game_training_seasons.pooling_report import check_alignment
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals


LABELS = {
    "ridge": "Pregame ridge",
    "baseline": "Ridge + projected co-play attention",
    "weighted_history": "Co-play + weighted team history",
    "gru_history": "Co-play + GRU team history",
}
ARMS = tuple(LABELS)
FITTED_ARMS = ARMS[1:]
PAIRS = (
    ("baseline", "ridge"),
    ("weighted_history", "baseline"),
    ("gru_history", "baseline"),
    ("gru_history", "weighted_history"),
)


def _summarize_test(contexts, predictions):
    game_ids = np.concatenate([context["test"][0] for context in contexts])
    paired = {}
    for candidate, reference in PAIRS:
        changes = np.concatenate([
            run["test"][candidate] - run["test"][reference] for run in predictions
        ])
        paired[f"{candidate}_vs_{reference}"] = {
            "candidate": candidate,
            "reference": reference,
            "difference": dict(zip(METRICS, changes.mean(axis=0).tolist())),
            "bootstrap": clustered_intervals(game_ids, changes),
        }
    return paired


def _markdown(report):
    info, summary = report["data"], report["summary"]
    seeds = ", ".join(str(run["seed"]) for run in report["runs"])
    lines = [
        "# Team history for pregame co-play forecasts", "",
        f"Chronological evaluation on {report['unique_test_games']:,} test games with seeds {seeds}. "
        "The player inputs, projected rotations and team histories use completed games from dates "
        "before the forecasted game. Fitted weights stay fixed through the test period while each "
        "completed game's stats and rotations become available for subsequent forecasts. "
        "During attention training, each ridge prediction comes from a fit using earlier "
        "training dates. Validation and test use ridge fitted on the full training period. "
        "Validation log loss chooses the checkpoint for each attention model.", "",
        *info["source_notes"], "",
        "Opponent overlap uses an independence approximation based on both teams’ projected participation. "
        "The forecast infers the roster from earlier appearances and uses only the available box-score data.", "",
    ]
    lines.extend(["| Split | Games used | Eligible before ridge warm-up | Eligible date range |",
                  "| --- | ---: | ---: | --- |"])
    for split, label in (("train", "Training"), ("dev", "Validation"), ("test", "Test")):
        dates = info["date_bounds"][split]
        if isinstance(dates, dict):
            dates = " to ".join(dates.values())
        elif isinstance(dates, (list, tuple)):
            dates = " to ".join(dates)
        lines.append(f"| {label} | {info['game_counts'][split]:,} | "
                     f"{info['eligible_counts'][split]:,} | {dates} |")
    lines.extend([
        "", f"Pregame inputs use {len(info['player_feature_names'])} player features and "
        f"{len(info['history_feature_names'])} historical team features. Forecasts require at least "
        f"{info['min_prior_team_games']} prior games for both teams. Projected rotations look back "
        f"up to {info['rotation_lookback_games']} games. The history encoders share parameters "
        f"across teams and read separate home and away windows of up to {info['history_length']} games. "
        f"The recency-weighted average has a half-life of {info['weighted_half_life_games']} games. "
        "The gated recurrent unit (GRU) processes the same inputs in time order.", "",
        "| Model | Validation log loss | Test log loss | Test winner accuracy |",
        "| --- | ---: | ---: | ---: |",
    ])
    for arm in ARMS:
        dev, test = (summary[split][arm] for split in SPLITS)
        lines.append(f"| {LABELS[arm]} | {_mean_sd(dev['log_loss'])} | "
                     f"{_mean_sd(test['log_loss'])} | {_mean_sd(test['accuracy'], percent=True)} |")
    selected = LABELS[report["selected_by_dev"]]
    lines.extend([
        "", f"Validation log loss favors **{selected}** among all arms. Values show the mean and "
        "sample standard deviation across seeds.", "",
        "## Paired changes on the test games", "",
        "Differences subtract the second model from the first. The 95% intervals resample whole "
        "games with the fitted models fixed and keep repeated predictions of a game together across seeds.",
        "",
        "| Comparison | Change in log loss | Change in accuracy (percentage points) |",
        "| --- | ---: | ---: |",
    ])
    for pair in report["paired_test"].values():
        first, second = LABELS[pair["candidate"]], LABELS[pair["reference"]]
        lines.append(f"| {first} vs {second} | {_difference(pair, 'log_loss', 1, 4)} | "
                     f"{_difference(pair, 'accuracy', 100, 2)} |")
    if "linear_control" in report:
        control = report["linear_control"]
        dev, test = (control[split]["ridge_with_history"] for split in SPLITS)
        accuracy, loss = test
        lower, upper = control["test"]["paired"]["intervals"]["log_loss"]
        lines.extend([
            "", "## Linear history control", "",
            "The attention variants stopped improving within the first two epochs. "
            "A follow-up control added the home-minus-away weighted history directly to the ridge design, "
            "using the same forecast dates and forward-chaining folds.", "",
            f"Ridge with weighted history reached {accuracy:.2%} test accuracy and {loss:.4f} test log loss "
            f"({dev[1]:.4f} validation log loss). The paired test log-loss change versus pregame ridge "
            f"was {control['test']['change'][1]:+.4f} with a 95% interval [{lower:+.4f}, {upper:+.4f}].",
        ])
    lines.extend(["", f"[Training and validation loss by seed]({report['loss_plot']})"])
    return "\n".join(lines) + "\n"


def write_report(output, seeds, *, info):
    """Save per-seed metrics, paired intervals, and a readable pregame report."""
    output, seeds = Path(output), tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require distinct training seeds")
    runs, contexts, predictions = zip(*(
        _load_run(output, seed, FITTED_ARMS, ARMS) for seed in seeds
    ))
    if any(run["protocol"] != "chronological" for run in runs):
        raise ValueError("Pregame forecasting requires chronological evaluation")
    for context in contexts[1:]:
        for split in SPLITS:
            check_alignment(contexts[0][split], context[split], f"fixed chronological {split} split")

    summary = _summaries(runs, ARMS)
    games = len(contexts[0]["test"][0])
    report = dict(
        protocol="chronological",
        data=info,
        runs=runs,
        summary=summary,
        selected_by_dev=min(ARMS, key=lambda arm: summary["dev"][arm]["log_loss"]["mean"]),
        unique_test_games=games,
        test_predictions=games * len(seeds),
        paired_test=_summarize_test(contexts, predictions),
        loss_plot=_plot_loss(output, runs, FITTED_ARMS, LABELS),
    )
    control = output / "linear_history_control.json"
    if control.is_file():
        report["linear_control"] = json.loads(control.read_text())
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "RESULTS.md").write_text(_markdown(report))
    return report
