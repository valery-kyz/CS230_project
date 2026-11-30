"""Compare shortlisted whole-game architectures on the project demo's original splits."""

import argparse
from pathlib import Path

import numpy as np

from ..whole_game_attention_comparison import REFERENCE
from .analyze import HERE, ROOT, PairedGames, interval
from .demo_report import SEEDS, SPLITS, compare


MODELS = {
    "0": "Demo · 32-wide players, 4 × 8 heads",
    "4": "Nonlinear player encoder · 507 → 64 → 32",
    "3": "64-wide players · 8 × 8 heads",
    "2": "32-wide players · 4 × 16 heads",
    "8b": "Remove opponent attention skip",
    "7": "LeakyReLU in the scorer · slope 0.01",
    "6": "Deeper block MLP · two 40-unit hidden layers",
}


def render(candidates):
    lines = [
        "# Strong candidates on the project demo splits", "",
        "The six challengers comprise the top five rivals by validation accuracy or by lowest validation "
        "log loss in the earlier nine-season capacity study. This extends the previous matched comparison "
        "of the nonlinear encoder. The five additional candidates were chosen before their demo-split fits. "
        "Each was fitted on the original demo assignments for seeds 42, 43 and 44, with the same frozen ridge, "
        "observed rotation inputs and checkpoint selection by validation log loss. "
        "Rows follow the original shortlist order after the demo. [Earlier study](RESULTS.md)", "",
        "## How the random splits differ", "",
        "| Per seed | Earlier capacity study | Project demo |",
        "|:---|:---|:---|",
        "| Games eligible for random assignment | All nine seasons, 2017–18 to 2025–26 | "
        "Only 2023–24 through 2025–26. The six older seasons enter training. |",
        "| Train / validation / test | 8,017 / 1,701 / 1,721 | "
        "10,267 / 582 / 590. Training includes 2,745 recent and 7,522 older games. |",
        "| Player profiles | Preceding regular season only | Preceding regular season where available, "
        "with the current season’s final profile for that phase as a fallback |",
        "| Preprocessing fit | Distinct profiles represented in the 8,017 training games | "
        "Distinct profiles represented in the 2,745 recent training games |", "",
        "The unit of random assignment is a whole game in both studies. Each seed has disjoint training, "
        "validation and test games. A game can change partitions across seeds. On seed 42, 73 of the demo's "
        "590 test games also belonged to the earlier study's test set. The change in accuracy between "
        "studies can reflect the training sample, the games evaluated and the profile policy.", "",
    ]
    for split in SPLITS:
        reference = candidates["4"][split]
        bootstrap = PairedGames(reference, 4000, 307)
        demo_accuracy, demo_loss = np.mean([p.scores()[:2] for p in reference.values()], axis=0)
        lines.extend([
            f"## {split.title()} results", "",
            "| ID | Model | Accuracy | Log loss | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |",
            "|:---|:---|---:|---:|---:|---:|",
            f"| 0 | {MODELS['0']} | {100 * demo_accuracy:.2f}% | {demo_loss:.4f} | — | — |",
        ])
        for variant, pairs in candidates.items():
            games = pairs[split]
            acc, loss = np.mean([p.scores()[2:] for p in games.values()], axis=0)
            acc_delta = bootstrap.estimate({s: p.encoder_accuracy - p.demo_accuracy for s, p in games.items()})
            loss_delta = bootstrap.estimate({s: p.encoder_loss - p.demo_loss for s, p in games.items()})
            lines.append(f"| {variant} | {MODELS[variant]} | {100 * acc:.2f}% | {loss:.4f} | "
                         f"{interval(acc_delta, 100, 2)} | {interval(loss_delta)} |")
        lines.append("")

    seed_headers = " | ".join(f"Seed {seed}" for seed in SEEDS)
    lines.extend(["## Test accuracy by seed", "", f"| ID | Model | {seed_headers} |",
                  "|:---|:---|" + "---:|" * len(SEEDS)])
    for variant, model_name in MODELS.items():
        if variant == "0":
            values = [candidates["4"]["test"][seed].demo_accuracy.mean() for seed in SEEDS]
        else:
            values = [candidates[variant]["test"][seed].encoder_accuracy.mean() for seed in SEEDS]
        scores = " | ".join(f"{value * 100:.2f}%" for value in values)
        lines.append(f"| {variant} | {model_name} | {scores} |")
    lines.extend([
        "", "Each seed receives equal weight. Changes are candidate minus demo. Positive accuracy change "
        "and negative log-loss change favor the candidate. The 95% intervals use 4,000 paired bootstrap "
        "draws from unique game IDs in each partition, sharing a game’s draw wherever it recurs across seeds. "
        "They describe individual model comparisons at the fitted checkpoints. Examining six challengers "
        "increases the chance of observing a favorable result from sampling variation.", "",
        "The models share one historical benchmark. Of its 1,521 distinct test games, 581 appeared in "
        "at least one validation set used during the earlier architecture search. Both that reuse and "
        "the repeated benchmark comparisons matter when interpreting small gains.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "artifacts/demo_candidates")
    parser.add_argument("--encoder-runs", type=Path, default=HERE / "artifacts/demo_matched")
    parser.add_argument("--reference", type=Path, default=ROOT / REFERENCE)
    parser.add_argument("--report", type=Path, default=HERE / "DEMO_CANDIDATES.md")
    args = parser.parse_args()
    candidates = {"4": compare(args.encoder_runs, args.reference)}
    for variant in ("3", "2", "8b", "7", "6"):
        model_id = f"variant_{variant}"
        candidates[variant] = compare(args.runs / model_id, args.reference, challenger=model_id)
    args.report.write_text(render(candidates))


if __name__ == "__main__":
    main()
