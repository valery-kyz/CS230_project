"""Compare dropout in the scorer of the chronological two-layer query + tanh model."""

from pathlib import Path

import keras
import numpy as np

from .opening_asof_data import FOLDS
from .opening_asof_report import cell
from .opening_forward_ridge import ROOT
from .opening_tanh_learning_rate_report import evaluate_runs
from .opening_tanh_report import paired_intervals


RUNS = {0.25: ("forward/tanh_q", 0.001, 64), 0.10: ("forward_scorer_dropout_0p1/tanh_q", 0.001, 64)}


def evaluate(season):
    outcomes, histories, _ = evaluate_runs(season, RUNS)
    for rate, (folder, _, _) in RUNS.items():
        model = keras.saving.load_model(ROOT / season / folder / "model.keras", compile=False)
        backbone = model.get_layer("coplay_backbone")
        scorer_rates = [layer.rate for layer in backbone.scorer.layers if isinstance(layer, keras.layers.Dropout)]
        np.testing.assert_array_equal(scorer_rates, [rate, rate])
        for block in (backbone.teammate, backbone.opponent):
            ff_rates = [layer.rate for layer in block.feed_forward.layers if isinstance(layer, keras.layers.Dropout)]
            np.testing.assert_array_equal([block.weight_dropout.rate, block.output_dropout.rate, *ff_rates], [.1] * 4)
    return outcomes, histories


def validation_stats(history):
    validation = np.r_[history["initial_validation_loss"], history["val_loss"]]
    epoch = history["selected_epoch"]
    return epoch, validation[epoch], validation[epoch + 10] - validation[epoch]


def report(outcomes, histories):
    earlier = FOLDS[:-1]
    lines = [
        "# Scorer dropout in the two-layer query + tanh model", "",
        "Both hidden layers of the final scorer used either 25% or 10% dropout during training. "
        "The teammate and opponent attention blocks used 10% dropout on attention weights, output "
        "updates and both feed-forward layers in both runs. Each model used Adam at 0.001, batch size "
        "64, seed 42, the same chronological ridge offsets and the same training and validation games. "
        "The minimum validation win log loss selected the checkpoint. The opening games have been used "
        "in earlier experiments.", "",
        "## Winners and win probabilities", "",
        "Each earlier opening receives equal weight in the historical mean. Season cells list correct "
        "winner picks, accuracy and win log loss.", "",
        "| Scorer dropout | Earlier mean best validation loss | Earlier mean opening accuracy / loss | "
        + " | ".join(FOLDS) + " |",
        "| ---: | ---: | ---: |" + " ---: |" * len(FOLDS),
    ]
    for rate in RUNS:
        val = np.mean([validation_stats(histories[s][rate])[1] for s in earlier])
        acc, loss = np.mean([outcomes[s][rate].mean(axis=0) for s in earlier], axis=0)
        lines.append(f"| {rate:.0%} | {val:.4f} | {acc:.2%} / {loss:.4f} | "
                     + " | ".join(cell(outcomes[s][rate]) for s in FOLDS) + " |")
    lines += ["", "## Validation after the selected checkpoint", "",
              "The ten-epoch change is validation loss ten epochs after the selected checkpoint minus "
              "its value at selection. Higher values indicate faster deterioration over this interval.", "",
              "| Opening | Scorer dropout | Saved epoch | Best validation loss | Change after ten epochs |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for s in FOLDS:
        for rate in RUNS:
            epoch, best, drift = validation_stats(histories[s][rate])
            lines.append(f"| {s} | {rate:.0%} | {epoch} | {best:.4f} | {drift:+.4f} |")
    lines += ["", "## Paired opening results", "",
              "Differences compare 10% minus 25% dropout. The intervals resample games within each "
              "opening and condition on these fitted checkpoints.", "",
              "| Openings | Accuracy change, percentage points (95% interval) | Log loss change (95% interval) |",
              "| --- | ---: | ---: |"]
    for label, seasons in (("Earlier three", earlier), (FOLDS[-1], FOLDS[-1:])):
        deltas = [outcomes[s][.1] - outcomes[s][.25] for s in seasons]
        (acc, lo, hi), (loss, low, high) = paired_intervals(deltas)
        lines.append(f"| {label} | {100*acc:+.2f} ({100*lo:+.2f}, {100*hi:+.2f}) | "
                     f"{loss:+.4f} ({low:+.4f}, {high:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "Use the prepared data and baseline fits from the "
              "[chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).", "", "```sh",
              "for season in " + " ".join(FOLDS) + "; do",
              "  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model tanh_q --scorer-dropout 0.1',
              "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_scorer_dropout_report", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    outcomes, histories = {}, {}
    for season in FOLDS:
        outcomes[season], histories[season] = evaluate(season)
    Path(__file__).with_name("OPENING_SCORER_DROPOUT.md").write_text(report(outcomes, histories))
