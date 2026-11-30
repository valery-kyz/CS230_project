"""Compare the nonlinear player encoder to the archived demo on matched games."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..whole_game_attention_comparison import REFERENCE
from .analyze import HERE, ROOT, PairedGames, game_metrics, interval


DEMO = "ridge_coplay_attention"
CHALLENGER = "nonlinear_player_encoder"
SEEDS = (42, 43, 44)
SPLITS = ("validation", "test")


@dataclass
class MatchedGames:
    ids: pd.Index
    wins: np.ndarray
    demo_loss: np.ndarray
    demo_accuracy: np.ndarray
    encoder_loss: np.ndarray
    encoder_accuracy: np.ndarray

    def scores(self):
        return np.array([self.demo_accuracy.mean(), self.demo_loss.mean(),
                         self.encoder_accuracy.mean(), self.encoder_loss.mean()])


def compare(runs, reference, challenger=CHALLENGER):
    pairs = {split: {} for split in SPLITS}
    for seed in SEEDS:
        directory = runs / f"seed_{seed}"
        archive = reference / f"seed_{seed}" / "run"
        run = json.loads((directory / "comparison.json").read_text())
        if (run["seed"] != seed or Path(run["reference"]).resolve() != archive.parent.resolve()
                or run["games"] != {"train": 10267, "validation": 582, "test": 590}):
            raise ValueError(f"Run at {directory} does not match the nine-season demo split")
        for split in SPLITS:
            filename = f"predictions-{split}.parquet"
            demo, encoder = [pd.read_parquet(path / filename).set_index("game_id").sort_index()
                             for path in (archive / DEMO, directory / challenger)]
            pd.testing.assert_index_equal(demo.index, encoder.index)
            if (not demo.index.is_unique or demo.index.hasnans or len(demo) != run["games"][split]
                    or not demo.home_win.isin([0, 1]).all()):
                raise ValueError(f"Invalid game IDs or labels for {split}, seed {seed}")
            np.testing.assert_array_equal(demo.home_win, encoder.home_win)
            np.testing.assert_allclose(demo.base_logit, encoder.base_logit, rtol=0, atol=1e-9)
            wins = demo.home_win.to_numpy(dtype=bool)
            pair = MatchedGames(demo.index, wins, *game_metrics(demo.total_logit.to_numpy(), wins),
                                *game_metrics(encoder.total_logit.to_numpy(), wins))
            archived = json.loads((archive / f"metrics-{split}.json").read_text())["models"][DEMO]
            fitted = run["models"][challenger][split]
            np.testing.assert_allclose(pair.scores(), [archived["winner_accuracy"], archived["win_log_loss"],
                                                       fitted["winner_accuracy"], fitted["win_log_loss"]],
                                       rtol=0, atol=1e-9)
            pairs[split][seed] = pair
        if len(pairs["validation"][seed].ids.intersection(pairs["test"][seed].ids)):
            raise ValueError(f"Validation and test overlap within seed {seed}")
    labels = pd.concat([pd.Series(pair.wins, index=pair.ids)
                        for split in pairs.values() for pair in split.values()])
    if labels.groupby(level=0).nunique().max() != 1:
        raise ValueError("A repeated game ID has different labels across the demo splits")
    return pairs


def summary(pairs):
    lines = [
        "# Nonlinear player encoder on the project demo benchmark", "",
        "The incumbent uses a linear 507 → 32 player projection. The challenger uses "
        "507 → 64 → ReLU → 32. Both use the same frozen ridge, four attention heads with eight "
        "channels each, and observed minutes and court overlap.", "",
        "The demo randomly splits games from the three most recent seasons and adds the six older "
        "seasons to training. Each seed has 10,267 training, 582 validation and 590 test games. "
        "Opening profiles use the current season’s final profile for the corresponding phase when "
        "the previous regular-season profile is missing. Normalization uses the recent training games. "
        "The earlier capacity study randomly split all nine seasons, used 8,017 training games, "
        "and used strict prior-season profiles. Its 70.59% validation accuracy for the nonlinear "
        "encoder and 69.66% for its control describe that earlier protocol. [Capacity study](RESULTS.md)", "",
        "| Partition | Demo accuracy | Demo log loss | Encoder accuracy | Encoder log loss | "
        "Accuracy change, pp [95% CI] | Log-loss change [95% CI] |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    individual = []
    for split, games in pairs.items():
        scores = np.array([pair.scores() for pair in games.values()])
        demo_acc, demo_loss, encoder_acc, encoder_loss = scores.mean(axis=0)
        paired = PairedGames(games, 4000, 307)
        acc = paired.estimate({s: p.encoder_accuracy - p.demo_accuracy for s, p in games.items()})
        loss = paired.estimate({s: p.encoder_loss - p.demo_loss for s, p in games.items()})
        lines.append(f"| {split.title()} | {100 * demo_acc:.2f}% | {demo_loss:.4f} | {100 * encoder_acc:.2f}% "
                     f"| {encoder_loss:.4f} | {interval(acc, 100, 2)} | {interval(loss)} |")
        for seed, (acc0, loss0, acc1, loss1) in zip(games, scores, strict=True):
            individual.append(f"| {split.title()} | {seed} | {100 * acc0:.2f}% | {loss0:.4f} | "
                              f"{100 * acc1:.2f}% | {loss1:.4f} |")
    lines.extend([
        "", "Each seed receives equal weight. Deltas are encoder minus demo. The 95% intervals "
        "use 4,000 paired bootstrap draws by unique game ID within each partition, sharing each "
        "game’s draw across seeds. They treat the fitted checkpoints as fixed.", "",
        "Each model trained on its seed’s training games and selected its checkpoint by validation "
        "log loss. The test scores describe held-out games within each demo split. Of the 1,521 "
        "distinct demo test games, 581 also appeared in at least one of the earlier capacity study’s "
        "validation sets.", "",
        "## Results by seed", "",
        "| Partition | Seed | Demo accuracy | Demo log loss | Encoder accuracy | Encoder log loss |",
        "|:---|---:|---:|---:|---:|---:|", *individual, "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "artifacts/demo_matched")
    parser.add_argument("--reference", type=Path, default=ROOT / REFERENCE)
    parser.add_argument("--report", type=Path, default=HERE / "DEMO_COMPARISON.md")
    args = parser.parse_args()
    args.report.write_text(summary(compare(args.runs, args.reference)))


if __name__ == "__main__":
    main()
