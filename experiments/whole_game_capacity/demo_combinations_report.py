"""Compare jointly trained capacity variants with their component models and probability blends."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..whole_game_attention_comparison import REFERENCE
from .analyze import HERE, ROOT, PairedGames, interval
from .demo_report import SEEDS, SPLITS, compare


PAIRS = {"2_7": ("2", "7"), "6_7": ("6", "7")}
NAMES = {
    "0": "Current demo",
    "2": "Four 16-channel heads",
    "6": "Two 40-unit hidden layers per block",
    "7": "LeakyReLU scorer",
    "blend_2_7": "Wider heads + LeakyReLU, 50/50 blend",
    "2_7": "Wider heads + LeakyReLU, jointly trained",
    "blend_6_7": "Deeper MLP + LeakyReLU, 50/50 blend",
    "6_7": "Deeper MLP + LeakyReLU, jointly trained",
}


@dataclass
class Scores:
    loss: np.ndarray
    accuracy: np.ndarray

    def means(self):
        return self.accuracy.mean(), self.loss.mean()


def load_scores(singles, combinations, reference):
    """Validate stored predictions and group per-game metrics by partition, model and seed."""
    scores = {split: {model: {} for model in NAMES} for split in SPLITS}
    singles_probability = {}
    base_games = {}
    for model in ("2", "6", "7", *PAIRS):
        folder = f"variant_{model}"
        directory = (combinations if model in PAIRS else singles) / folder
        matched = compare(directory, reference, challenger=folder)
        if model == "2":
            base_games = matched
        for split in SPLITS:
            for seed, pair in matched[split].items():
                base = base_games[split][seed]
                pd.testing.assert_index_equal(pair.ids, base.ids)
                np.testing.assert_array_equal(pair.wins, base.wins)
                if model == "2":
                    scores[split]["0"][seed] = Scores(pair.demo_loss, pair.demo_accuracy)
                scores[split][model][seed] = Scores(pair.encoder_loss, pair.encoder_accuracy)
                if model not in PAIRS:
                    prediction_file = directory / f"seed_{seed}" / folder / f"predictions-{split}.parquet"
                    prediction = pd.read_parquet(prediction_file, columns=["game_id", "home_win_probability"])
                    probability = prediction.set_index("game_id").sort_index().home_win_probability
                    pd.testing.assert_index_equal(probability.index, base.ids)
                    np.testing.assert_allclose(np.where(base.wins, probability, 1 - probability),
                                               np.exp(-pair.encoder_loss), atol=1e-12, rtol=1e-12)
                    singles_probability[split, model, seed] = probability.to_numpy()

    for split, models in scores.items():
        for joint, (first, second) in PAIRS.items():
            for seed, base in base_games[split].items():
                prob = (singles_probability[split, first, seed] + singles_probability[split, second, seed]) / 2
                # Average the two likelihoods of the observed winner in log space.
                loss = np.log(2) - np.logaddexp(-models[first][seed].loss, -models[second][seed].loss)
                accuracy = ((prob > 0.5) == base.wins).astype(float)
                models[f"blend_{joint}"][seed] = Scores(loss, accuracy)
    return scores, base_games


def render(scores, base_games):
    lines = [
        "# Jointly trained changes and 50/50 prediction blends", "",
        "Each experiment combines a scorer using LeakyReLU (slope 0.01) with one other change. "
        "The first widens four attention heads from 8 to 16 channels within a 32-dimensional player "
        "representation. The second replaces the 64-unit hidden layer in each attention block’s MLP "
        "with two 40-unit layers. Both retain the frozen ridge and both attention skip connections.", "",
        "The joint models fit both changes together. Each 50/50 blend averages the two separately trained "
        "models’ home-win probabilities for the same game and seed. All models use the original demo "
        "splits and the same observed rotations. Checkpoints were selected by validation log loss. "
        "[Individual architectures on these splits](DEMO_CANDIDATES.md)", "",
        "| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss |",
        "|:---|---:|---:|---:|---:|",
    ]
    for model, name in NAMES.items():
        values = []
        for split in SPLITS:
            accuracy, loss = np.mean([v.means() for v in scores[split][model].values()], axis=0)
            values.extend([f"{accuracy:.2%}", f"{loss:.4f}"])
        lines.append(f"| {name} | " + " | ".join(values) + " |")

    bootstrap = {split: PairedGames(base_games[split], 4000, 307) for split in SPLITS}
    test = scores["test"]
    lines.extend([
        "", "## Paired test comparisons", "",
        "Each row subtracts the comparison model’s score from the first model’s score. "
        "Positive accuracy changes and negative log-loss changes favor the first model.", "",
        "| Model | Comparison | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |",
        "|:---|:---|---:|---:|",
    ])
    for joint, (first, second) in PAIRS.items():
        blend = f"blend_{joint}"
        comparisons = ((joint, "0"), (joint, first), (joint, second), (joint, blend), (blend, "0"))
        for model, other in comparisons:
            accuracy = bootstrap["test"].estimate({s: test[model][s].accuracy - test[other][s].accuracy
                                                   for s in SEEDS})
            loss = bootstrap["test"].estimate({s: test[model][s].loss - test[other][s].loss for s in SEEDS})
            lines.append(f"| {NAMES[model]} | {NAMES[other]} | {interval(accuracy, 100, 2)} | {interval(loss)} |")

    lines.extend([
        "", "## Interaction in log loss", "",
        "The interaction is joint loss − first single loss − second single loss + demo loss. "
        "Zero means the two changes have additive effects on this scale. A negative value means "
        "the joint model’s loss is lower than the two individual changes would predict. A model can "
        "show a favorable interaction and still have higher loss than the demo.", "",
        "| Joint model | Validation interaction [95% CI] | Test interaction [95% CI] |",
        "|:---|---:|---:|",
    ])
    for joint, (first, second) in PAIRS.items():
        contrasts = []
        for split in SPLITS:
            models = scores[split]
            differences = {s: models[joint][s].loss - models[first][s].loss
                           - models[second][s].loss + models["0"][s].loss for s in SEEDS}
            contrasts.append(interval(bootstrap[split].estimate(differences)))
        lines.append(f"| {NAMES[joint]} | " + " | ".join(contrasts) + " |")

    lines.extend([
        "", "## Test results by seed", "",
        "Each cell gives winner accuracy and win log loss. Each seed has 590 test games.", "",
        "| Model | " + " | ".join(f"Seed {s}" for s in SEEDS) + " |",
        "|:---|" + "---:|" * len(SEEDS),
    ])
    for model, name in NAMES.items():
        values = [f"{a:.2%}, {loss:.4f}" for a, loss in (test[model][s].means() for s in SEEDS)]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    lines.extend([
        "", "The reported averages give the three fits equal weight. The intervals use 4,000 paired "
        "bootstrap draws by game ID within each partition. Each sampled game receives the same draw "
        "wherever it recurs across seeds. Intervals are pointwise and conditional on the fitted models. "
        "The demo test games have been used in previous architecture comparisons, and the blends’ "
        "validation results motivated these joint fits. A fresh set of games would provide an independent "
        "check on any apparent gain.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--singles", type=Path, default=HERE / "artifacts/demo_candidates")
    parser.add_argument("--combinations", type=Path, default=HERE / "artifacts/demo_combinations")
    parser.add_argument("--reference", type=Path, default=ROOT / REFERENCE)
    parser.add_argument("--report", type=Path, default=HERE / "DEMO_COMBINATIONS.md")
    args = parser.parse_args()
    scores, base_games = load_scores(args.singles, args.combinations, args.reference)
    args.report.write_text(render(scores, base_games))


if __name__ == "__main__":
    main()
