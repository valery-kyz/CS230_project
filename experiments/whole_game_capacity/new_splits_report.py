"""Compare the demo, its challengers and two fixed probability blends on new random game splits."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..whole_game_attention_comparison import REFERENCE
from .analyze import HERE, ROOT, PairedGames, game_metrics, interval


SEEDS = (45, 46, 47)
COUNTS = {"train": 10267, "validation": 582, "test": 590}
FITTED = ("0", "2", "7", "6", "3", "2+7")
BLENDS = {"blend_2_7": ("2", "7"), "blend_6_7": ("6", "7")}
PRIMARY = "blend_2_7"
NAMES = {
    "0": "Current demo",
    PRIMARY: "Wider heads + LeakyReLU, 50/50 blend",
    "blend_6_7": "Deeper MLP + LeakyReLU, 50/50 blend",
    "2": "Four 16-channel heads",
    "7": "LeakyReLU scorer",
    "6": "Two 40-unit hidden layers per block",
    "3": "64-wide player vectors, eight 8-channel heads",
    "2+7": "Wider heads + LeakyReLU, jointly trained",
}


@dataclass
class SplitScores:
    ids: pd.Index
    accuracy: pd.DataFrame
    loss: pd.DataFrame


def read_games(data, split):
    with np.load(data / f"{split}.npz", allow_pickle=False) as partition:
        ids = pd.Index(partition["game_id"], name="game_id")
        wins = partition["home_win"]
    if not ids.is_unique or ids.hasnans or not np.isin(wins, [0, 1]).all():
        raise ValueError(f"Invalid game IDs or labels in {data}/{split}.npz")
    return pd.Series(wins.astype(bool), index=ids).sort_index()


def earlier_games(demo_archive, strict_splits):
    old_test, selection = set(), set()
    for seed in (42, 43, 44):
        data = demo_archive / f"seed_{seed}" / "data"
        old_test.update(read_games(data, "test").index)
        selection.update(read_games(data, "validation").index)
        selection.update(read_games(strict_splits / f"seed_{seed}", "validation").index)
    return old_test, selection | old_test


def load_partition(runs, seed, split, wins):
    accuracy, loss, probability = {}, {}, {}
    demo_ridge = None
    for model in FITTED:
        directory = runs / f"variant_{model.replace('+', '_')}"
        result = json.loads((directory / "result.json").read_text())
        if result["seed"] != seed or result["variant"] != model or result["games"] != COUNTS:
            raise ValueError(f"Model or seed mismatch at {directory}")
        saved = pd.read_parquet(directory / f"predictions-{split}.parquet").set_index("game_id").sort_index()
        pd.testing.assert_index_equal(saved.index, wins.index)
        np.testing.assert_array_equal(saved.home_win, wins)
        logits = saved.total_logit.to_numpy(dtype=float)
        base = saved.base_logit.to_numpy(dtype=float)
        if not np.isfinite(logits).all() or not np.isfinite(base).all():
            raise ValueError(f"Nonfinite logits in {directory}/{split}")
        if model == "0":
            demo_ridge = base
        else:
            np.testing.assert_allclose(base, demo_ridge, rtol=0, atol=1e-9)
        probability[model] = saved.home_win_probability.to_numpy(dtype=float)
        np.testing.assert_allclose(probability[model], np.exp(-np.logaddexp(0, -logits)), rtol=0, atol=1e-12)
        loss[model], accuracy[model] = game_metrics(logits, wins.to_numpy())
        recorded = result[split]
        np.testing.assert_allclose([accuracy[model].mean(), loss[model].mean()],
                                   [recorded["winner_accuracy"], recorded["win_log_loss"]], rtol=0, atol=1e-9)

    for name, (first, second) in BLENDS.items():
        probability_average = (probability[first] + probability[second]) / 2
        accuracy[name] = ((probability_average > 0.5) == wins.to_numpy()).astype(float)
        # Same arithmetic probability average, evaluated stably for the observed winner.
        loss[name] = np.log(2.0) - np.logaddexp(-loss[first], -loss[second])
    return SplitScores(wins.index, pd.DataFrame(accuracy, index=wins.index), pd.DataFrame(loss, index=wins.index))


def load_runs(root):
    scores = {"validation": {}, "test": {}}
    for seed in SEEDS:
        runs = root / f"seed_{seed}"
        data = runs / "data"
        manifest = json.loads((data / "manifest.json").read_text())
        protocol = (manifest["split_settings"]["seed"], manifest["split_strategy"],
                    manifest["profile_timing"], manifest["training_seasons"], manifest["preprocessing_fit_games"])
        if protocol != (seed, "shuffled", "opening-fill", 9, 2745):
            raise ValueError(f"Unexpected demo split protocol in {data}")
        games = {split: read_games(data, split) for split in COUNTS}
        if ({k: len(v) for k, v in games.items()} != COUNTS or
                len(set().union(*(s.index for s in games.values()))) != sum(COUNTS.values())):
            raise ValueError(f"Unexpected partition sizes or repeated game IDs within seed {seed}")
        for split in scores:
            scores[split][seed] = load_partition(runs, seed, split, games[split])
    return scores


def mean_scores(group, model):
    return np.mean([[s.accuracy[model].mean(), s.loss[model].mean()] for s in group.values()], axis=0)


def difference(group, model, paired, metric):
    return paired.estimate({seed: (getattr(s, metric)[model] - getattr(s, metric)["0"]).to_numpy()
                            for seed, s in group.items()})


def render(scores, old_test, prior_selection):
    validation, test = scores["validation"], scores["test"]
    bootstrap = PairedGames(test, 4000, 307)
    test_ids = set().union(*(s.ids for s in test.values()))
    acc = difference(test, PRIMARY, bootstrap, "accuracy")
    loss = difference(test, PRIMARY, bootstrap, "loss")
    lines = [
        "# Model comparison on three additional random game splits", "",
        "Before fitting, we chose the equal-weight average of the wider-head and LeakyReLU models’ home-win "
        "probabilities as the primary challenger to the original demo architecture. Each blend "
        "pairs predictions for the same seed and game. The other models are exploratory comparisons.", "",
        "Each seed (45, 46, 47) determines the game assignment, the ridge cross-validation folds and "
        "the neural initialization. Every model was retrained. Each split has 10,267 training, 582 "
        "validation and 590 test games. Games from 2023–24 through 2025–26 were shuffled. The six "
        "older seasons stayed in training. Player profiles, observed minutes and overlap, and checkpoint "
        "selection by validation log loss follow the project demo protocol.", "",
        f"Across these splits, the primary blend’s mean test accuracy change versus the demo was "
        f"**{interval(acc, 100, 2)} percentage points**. Its test log-loss change was **{interval(loss)}**. "
        "Brackets give paired 95% intervals.", "",
        "| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss | Test accuracy change, pp [95% CI] | Test log-loss change [95% CI] |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, name in NAMES.items():
        val_acc, val_loss = mean_scores(validation, model)
        test_acc, test_loss = mean_scores(test, model)
        changes = "— | —" if model == "0" else (
            f"{interval(difference(test, model, bootstrap, 'accuracy'), 100, 2)} | "
            f"{interval(difference(test, model, bootstrap, 'loss'))}")
        lines.append(f"| {name} | {val_acc:.2%} | {val_loss:.4f} | {test_acc:.2%} | {test_loss:.4f} | {changes} |")
    lines.extend([
        "", "Previously, on seeds 42–44, the demo scored 72.99% test accuracy and 0.5136 log loss. "
        "The primary blend scored 73.22% and 0.5113, a +0.23 percentage-point accuracy change "
        "(paired 95% interval −1.02 to +1.54). The deeper-MLP blend scored 72.66% and 0.5121. "
        "[Earlier matched results](DEMO_COMBINATIONS.md)", "",
        "## Test results by seed", "",
        "Each cell gives winner accuracy and log loss.", "",
        "| Model | Seed 45 | Seed 46 | Seed 47 |", "|:---|---:|---:|---:|",
    ])
    for model, name in NAMES.items():
        cells = [f"{test[s].accuracy[model].mean():.2%}, {test[s].loss[model].mean():.4f}" for s in SEEDS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    subset = {}
    for seed, s in test.items():
        keep = ~s.ids.isin(prior_selection)
        subset[seed] = SplitScores(s.ids[keep], s.accuracy.loc[keep], s.loss.loc[keep])
    lines.extend([
        "", "## Previously evaluated games", "",
        f"The 1,770 test predictions cover {len(test_ids):,} distinct games. Of these, "
        f"{len(test_ids & old_test):,} appeared in the original demo test sets. These are new random "
        "assignments of the same historical cohort.", "",
        f"Removing every game that appeared in the earlier strict-study validation sets or the original "
        f"demo validation or test sets leaves {len(test_ids - prior_selection):,} distinct games and "
        f"{sum(len(s.ids) for s in subset.values()):,} test predictions "
        f"({', '.join(str(len(subset[s].ids)) for s in SEEDS)} by seed).",
    ])
    if all(len(s.ids) for s in subset.values()):
        paired_subset = PairedGames(subset, 4000, 307)
        baseline = mean_scores(subset, "0")
        primary = mean_scores(subset, PRIMARY)
        lines.extend([
            "", f"On this smaller subset the demo scored {baseline[0]:.2%} accuracy and {baseline[1]:.4f} log loss. "
            f"The primary blend scored {primary[0]:.2%} and {primary[1]:.4f}. The paired accuracy change was "
            f"{interval(difference(subset, PRIMARY, paired_subset, 'accuracy'), 100, 2)} percentage points "
            f"and the log-loss change was {interval(difference(subset, PRIMARY, paired_subset, 'loss'))}. "
            "This subset is descriptive. Its games can have appeared in earlier training sets.",
        ])
    lines.extend([
        "", "Means weight each seed equally. Intervals use 4,000 paired bootstrap draws of unique game IDs, "
        "resampling a game together wherever it recurs across seeds. The intervals are pointwise and "
        "conditional on the fitted models. Performance on a new season remains an open question.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "artifacts/new_demo_splits")
    parser.add_argument("--original-demo", type=Path, default=ROOT / REFERENCE)
    parser.add_argument("--strict-splits", type=Path, default=HERE / "artifacts/data")
    parser.add_argument("--report", type=Path, default=HERE / "NEW_SPLITS.md")
    args = parser.parse_args()
    scores = load_runs(args.runs)
    prior_test, selection = earlier_games(args.original_demo, args.strict_splits)
    args.report.write_text(render(scores, prior_test, selection))


if __name__ == "__main__":
    main()
