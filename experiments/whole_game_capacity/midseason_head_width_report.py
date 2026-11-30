"""Compare four 8-channel and four 32-channel heads on the same chronological games."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import metrics, read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from .midseason_attention import measure
from .midseason_data import DATA
from .midseason_fit import HYBRID_VARIANTS  # Imports the registered checkpoint layers.
from .midseason_report import SPLITS, changes


BASELINE = "hybrid_42"
WIDE = "hybrid_4x32_42"


def compare_panel(models, data, dates):
    ids = pd.Index(data["game_id"], name="game_id")
    if not ids.is_unique or not dates.index.is_unique or set(ids) != set(dates.index):
        raise ValueError("Game IDs must match the expected panel")
    np.testing.assert_array_equal(data["home_win"], data["margin"] > 0)
    frame = pd.DataFrame({"home_win": data["home_win"]}, index=ids)
    scores = {name: score(model, data, ATTENTION_INPUTS) for name, model in models.items()}
    np.testing.assert_allclose(scores[WIDE]["base_logit"], scores[BASELINE]["base_logit"], rtol=0, atol=1e-9)
    predictions = {}
    for name, outputs in scores.items():
        logits, probabilities, winners = outcome(outputs)
        frame[name] = probabilities
        np.testing.assert_allclose(logits, outputs["base_logit"] + outputs["correction_logit"], rtol=0, atol=1e-9)
        predictions[name] = {"correct": int((winners == data["home_win"]).sum()), **metrics(outputs, data["home_win"])}
    return {
        "games": len(ids), "dates": f"{dates.min()} to {dates.max()}", "predictions": predictions,
        "difference": changes(frame, WIDE, BASELINE), "attention": measure(models, data, pool_ensemble=False),
    }


def markdown(panels, fits, train):
    baseline, wide = fits[BASELINE], fits[WIDE]
    lines = [
        "# Four 32-dimensional attention heads on chronological NBA games", "",
        f"The two ridge + co-play models trained on {train['count']:,} games through {train['last_date']} "
        f"with seed {wide['training_seed']}. The baseline uses eight query, key and value dimensions per head. "
        "The challenger uses 32 per head in both the teammate and opponent blocks. Each block projects its four "
        "heads back to a 32-dimensional player vector. Both use the same ridge predictions, previous-season "
        "player profiles and actual game rotations.", "",
        f"Validation log loss selected epoch {baseline['selected_epoch']} for the baseline and epoch "
        f"{wide['selected_epoch']} for the challenger. The neural parameter counts were "
        f"{baseline['trainable_parameters']:,} and {wide['trainable_parameters']:,}, respectively.", "",
        "| Panel | Dates | Games | 4 × 8 correct | Accuracy | Log loss | 4 × 32 correct | Accuracy | Log loss |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, panel in panels.items():
        cells = [f"{m['correct']} | {m['winner_accuracy']:.2%} | {m['win_log_loss']:.4f}"
                 for m in (panel["predictions"][BASELINE], panel["predictions"][WIDE])]
        lines.append(f"| {SPLITS[split]} | {panel['dates']} | {panel['games']} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Attention concentration", "",
        "For each player and each head, the peak is the largest weight across eligible players. Both teams "
        "are included. Rows require at least two eligible players. Each cell gives the mean peak and the "
        "percentage of head rows with a peak above 99%.", "",
        "| Panel | 4 × 8 teammate | 4 × 32 teammate | 4 × 8 opponent | 4 × 32 opponent |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, panel in panels.items():
        stages = [panel["attention"][name][stage] for stage in ("teammate", "opponent") for name in (BASELINE, WIDE)]
        cells = [f"{s['mean_top_weight']:.2%} / {s['rows_over_99pct']:.2%}" for s in stages]
        lines.append(f"| {SPLITS[split]} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Paired holdout differences", "",
        "Changes are the wider model minus the baseline. The 95% intervals resample games in 4,000 paired "
        "bootstrap draws with both checkpoints fixed. Each holdout has appeared in earlier project analyses.", "",
        "| Panel | Corrected picks | Newly wrong picks | Accuracy change, percentage points (95% interval) | "
        "Log-loss change (95% interval) |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split in ("test", "forward"):
        diff = panels[split]["difference"]
        acc_low, acc_high = diff["paired_intervals"]["accuracy"]
        loss_low, loss_high = diff["paired_intervals"]["log_loss"]
        lines.append(f"| {SPLITS[split]} | {diff['wrong_to_correct']} | {diff['correct_to_wrong']} | "
                     f"{100*diff['accuracy']:+.2f} ({100*acc_low:+.2f}, {100*acc_high:+.2f}) | "
                     f"{diff['log_loss']:+.4f} ({loss_low:+.4f}, {loss_high:+.4f}) |")
    lines += [
        "", "## Reproduction", "",
        "Run from the repository root with the chronological data and the thread settings in the "
        "[training protocol](MIDSEASON.md).", "",
        "```sh",
        ".venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_42",
        ".venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_4x32_42",
        ".venv/bin/python -m experiments.whole_game_capacity.midseason_head_width_report",
        "```", "",
    ]
    return "\n".join(lines)


def main():
    models, fits = {}, {}
    digest = sha256((DATA / "manifest.json").read_bytes()).hexdigest()
    for name, head_width in ((BASELINE, 8), (WIDE, 32)):
        folder = DATA.parent / name
        fits[name] = json.loads((folder / "result.json").read_text())
        if name not in HYBRID_VARIANTS or fits[name]["model"] != name or fits[name]["data_manifest_sha256"] != digest:
            raise ValueError(f"Unexpected checkpoint configuration for {name}")
        models[name] = keras.saving.load_model(folder / "model.keras", compile=False)
        backbone = models[name].get_layer("coplay_backbone")
        for block in (backbone.teammate, backbone.opponent):
            for projection in (block.query_projection, block.key_projection, block.value_projection):
                np.testing.assert_equal(tuple(projection.kernel.shape), (32, 4 * head_width))
            np.testing.assert_equal(tuple(block.output_projection.kernel.shape), (4 * head_width, 32))
    for key in ("training_seed", "batch_size", "learning_rate", "epochs"):
        if fits[BASELINE][key] != fits[WIDE][key]:
            raise ValueError(f"Training configurations differ for {key}")
    archive = pd.read_parquet(DATA / "games.parquet").set_index("game_id", verify_integrity=True)
    panels = {}
    for split in SPLITS:
        if split == "forward":
            games, profiles = load_panel()
            data, _ = build_panel(DATA, games, profiles)
            dates = pd.Series({game["game_id"]: game["game_date"] for game, *_ in games})
        else:
            data = read_partition(DATA, split, ATTENTION_INPUTS)
            dates = archive.loc[archive.partition.eq(split), "game_date"]
        panels[split] = compare_panel(models, data, dates)
    for name, fit in fits.items():
        val = panels["validation"]["predictions"][name]
        np.testing.assert_allclose(val["win_log_loss"], fit["validation"]["win_log_loss"], atol=1e-7, rtol=0)
    train = json.loads((DATA.parent / "protocol.json").read_text())["development"]["train"]
    Path(__file__).with_name("HEAD_WIDTH.md").write_text(markdown(panels, fits, train))


if __name__ == "__main__":
    main()
