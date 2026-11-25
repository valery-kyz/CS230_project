"""Compare finalized chronological stint runs on the same held-out games."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stints_unfiltered_bce import train as base


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE / "outputs/feature_comparison/chronological_game/features_120"
COHORT = HERE.parent / "stints_game_split_vq32/data/chronological_game"
OUTPUT = HERE / "outputs/same_season_final"
SEEDS = (42, 43, 44)
MODELS = {
    "linear_l2_1e-01": "Linear player scores",
    "nonlinear_additive": "Nonlinear additive",
    "interaction_mlp": "Matchup MLP",
}
PROFILE_VERSIONS = ("previous_season", "same_season")
BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 42


def read_scores(directory, target, rows):
    measured = base.read_json(directory / "metrics.json")
    if measured.get("test_evaluated") is not True:
        raise ValueError(f"Finish test evaluation before comparing {directory}")
    with np.load(directory / "test_predictions.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["target"], target)
        np.testing.assert_array_equal(predictions["row_indices"], rows)
        logits = predictions["logits"].astype(np.float64)
    losses = np.logaddexp(0., logits) - target * logits
    observed = base.metrics(logits, target)
    saved = measured["test"]["model"]
    for metric in ("examples", "decisive_examples", "bce", "decisive_accuracy"):
        np.testing.assert_allclose(observed[metric], saved[metric], rtol=0., atol=1e-12)
    scores = {
        "train_bce": measured["train"]["model"]["bce"],
        "dev_bce": measured["dev"]["model"]["bce"],
        "test_bce": observed["bce"],
        "test_decisive_accuracy": observed["decisive_accuracy"],
        "checkpoint_epoch": measured["test"]["checkpoint_epoch"],
    }
    return scores, losses, measured["test"]["constant_baseline"]


def loss_plot(run_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"Previous season": "#716472", "Same season": "#116b86"}
    profile_roots = {"Previous season": PREVIOUS, "Same season": run_root}
    splits = {"train_bce": "Training", "dev_bce": "Validation"}
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", sharey="row")
    for column, model in enumerate(("nonlinear_additive", "interaction_mlp")):
        axes[0, column].set_title(MODELS[model], weight="bold")
        for name, root in profile_roots.items():
            histories = [pd.read_csv(root / model / f"seed_{seed}/history.csv").set_index("epoch") for seed in SEEDS]
            for row, (metric, label) in enumerate(splits.items()):
                axis = axes[row, column]
                for history in histories:
                    axis.plot(history.index, history[metric], color=colors[name], alpha=.24, linewidth=1)
                aligned = pd.concat([history[metric] for history in histories], axis=1, join="inner")
                axis.plot(aligned.index, aligned.mean(axis=1), color=colors[name], linewidth=2)
                axis.grid(axis="y", alpha=.25)
                axis.spines[["top", "right"]].set_visible(False)
                if column == 0:
                    axis.set_ylabel(f"{label} cross-entropy")
        axes[-1, column].set_xlabel("Epoch")
    legend = [Line2D([0], [0], color=color, lw=2, label=name) for name, color in colors.items()]
    figure.legend(handles=legend, loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .94))
    figure.savefig(run_root / "loss_curves.png", dpi=180)
    plt.close(figure)


def report(run_root, results):
    test = results["test_cohort"]
    constant = results["constant_baseline"]
    lines = [
        "# Stint models with same-season player profiles",
        "",
        f"Same game splits, 120 features, and model settings as the previous-season runs. "
        f"The test set has {test['stints']:,} stints from {test['games']:,} games, "
        f"including {test['decisive_stints']:,} non-ties. Cross-entropy includes ties as 0.5. "
        "Accuracy uses wins and losses, with 0.5 as the decision threshold.",
        "",
        "| Model | Previous test loss | Same-season test loss | Change in loss | 95% interval for change | Previous accuracy | Same-season accuracy | Change in accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Constant training average | {constant['bce']:.6f} | {constant['bce']:.6f} | 0.000000 | — | "
        f"{constant['decisive_accuracy']:.2%} | {constant['decisive_accuracy']:.2%} | 0.00 pp |",
    ]
    for model in results["models"].values():
        old, updated, delta = model["previous_season"], model["same_season"], model["change"]
        lo, hi = model["test_bce_change_game_bootstrap_95_ci"]
        lines.append(
            f"| {model['label']} | {old['test_bce']:.6f} | {updated['test_bce']:.6f} | "
            f"{delta['test_bce']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {old['test_decisive_accuracy']:.2%} | "
            f"{updated['test_decisive_accuracy']:.2%} | {delta['test_decisive_accuracy'] * 100:+.2f} pp |"
        )
    lowest_loss = min(results["models"].values(), key=lambda model: model["same_season"]["test_bce"])
    highest_accuracy = max(results["models"].values(), key=lambda model: model["same_season"]["test_decisive_accuracy"])
    lines.extend([
        "",
        f"Among the same-season runs, {lowest_loss['label']} had the lowest test loss "
        f"({lowest_loss['same_season']['test_bce']:.6f}) and {highest_accuracy['label']} had the highest "
        f"accuracy ({highest_accuracy['same_season']['test_decisive_accuracy']:.2%}).",
        "",
        "Lower cross-entropy is better. Each result averages scores from three fits. "
        "The paired interval resamples test games and keeps all stints from each sampled game together. "
        "It describes test-set variation for the fitted models. The fits share one split. "
        "The linear model uses the previously selected L2 strength of 0.1.",
        "",
        "Same-season regular-season profiles combine more recent statistics with complete player coverage "
        "and 102 verified zero shot-attempt counts. Statistics for a season can include the game being evaluated "
        "and later games. Interpret this as a retrospective comparison.",
        "",
        "![Training and validation loss by model and feature timing](loss_curves.png)",
        "",
        "Faint curves show individual seeds. Solid curves show their mean through the last epoch shared by all three.",
        "",
        "## Individual fits",
        "",
        "| Model | Seed | Previous validation loss | Same-season validation loss | Previous test loss | Same-season test loss | Previous accuracy | Same-season accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model in results["models"].values():
        for seed, scores in model["seeds"].items():
            old, updated = (scores[version] for version in PROFILE_VERSIONS)
            lines.append(
                f"| {model['label']} | {seed} | {old['dev_bce']:.6f} | {updated['dev_bce']:.6f} | "
                f"{old['test_bce']:.6f} | {updated['test_bce']:.6f} | "
                f"{old['test_decisive_accuracy']:.2%} | {updated['test_decisive_accuracy']:.2%} |"
            )
    (run_root / "RESULTS.md").write_text("\n".join(lines) + "\n")


def compare(run_root=OUTPUT):
    run_root = Path(run_root).resolve()
    with np.load(COHORT / "seed_42/test.npz", allow_pickle=False) as test:
        target, rows = test["target"], test["row_indices"]
    stints = pd.read_parquet(COHORT / "stints_audit.parquet", columns=["row_index", "game_id", "target"])
    test_stints = stints.iloc[rows]
    np.testing.assert_array_equal(test_stints["row_index"], rows)
    np.testing.assert_array_equal(test_stints["target"], target)
    games, game_index = np.unique(test_stints["game_id"], return_inverse=True)
    game_sizes = np.bincount(game_index)
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(len(games), size=(BOOTSTRAP_DRAWS, len(games)))
    sampled_stints = game_sizes[resamples].sum(axis=1)
    results = {
        "test_cohort": {"stints": len(rows), "decisive_stints": int((target != .5).sum()), "games": len(games)},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "sampling_unit": "paired test game"},
        "models": {},
    }
    profile_roots = dict(zip(PROFILE_VERSIONS, (PREVIOUS, run_root)))
    for candidate, name in MODELS.items():
        per_seed = {}
        loss_deltas = []
        for seed in SEEDS:
            per_seed[seed] = {}
            losses = {}
            for version, root in profile_roots.items():
                directory = root / candidate / f"seed_{seed}"
                scores, losses[version], constant = read_scores(directory, target, rows)
                per_seed[seed][version] = scores
                if results.setdefault("constant_baseline", constant) != constant:
                    raise ValueError("Same-label runs have different constant baselines")
            loss_deltas.append(losses["same_season"] - losses["previous_season"])

        measures = ("train_bce", "dev_bce", "test_bce", "test_decisive_accuracy")
        averages = {version: {metric: float(np.mean([scores[version][metric] for scores in per_seed.values()]))
                             for metric in measures} for version in PROFILE_VERSIONS}
        changes = {metric: averages["same_season"][metric] - averages["previous_season"][metric]
                   for metric in measures}
        stint_loss_delta = np.mean(loss_deltas, axis=0)
        np.testing.assert_allclose(stint_loss_delta.mean(), changes["test_bce"], rtol=0., atol=1e-12)
        game_loss_delta = np.bincount(game_index, weights=stint_loss_delta)
        bootstrap = game_loss_delta[resamples].sum(axis=1) / sampled_stints
        results["models"][candidate] = {
            "label": name, **averages, "change": changes, "seeds": per_seed,
            "test_bce_change_game_bootstrap_95_ci": np.quantile(bootstrap, [.025, .975]).tolist(),
        }

    loss_plot(run_root)
    base.write_json(run_root / "comparison.json", results)
    report(run_root, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=OUTPUT)
    compare(parser.parse_args().run_root)


if __name__ == "__main__":
    main()
