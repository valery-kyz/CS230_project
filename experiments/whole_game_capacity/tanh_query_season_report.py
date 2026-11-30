"""Compare the three fitted winner models on the audited 2026–27 opening panel."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_training_seasons.report import clustered_intervals
from .midseason_attention import measure
from .midseason_data import DATA
from .teammate_projection_fit import OUTPUT


LABELS = {"ridge": "Ridge alone", "original": "Original ridge + co-play",
          "tanh_q": "Ridge + co-play with tanh and two-layer queries"}
QUERY_DIR = OUTPUT / "chronological_42" / "tanh_q"


def score_panel():
    protocol = json.loads((DATA.parent / "protocol.json").read_text())
    manifest_hash = sha256((DATA / "manifest.json").read_bytes()).hexdigest()
    if sha256((DATA / "preprocessing.json").read_bytes()).hexdigest() != protocol["preprocessing_sha256"]:
        raise ValueError("The saved preprocessor differs from the midseason protocol")

    panel, profiles = load_panel()
    data, _ = build_panel(DATA, panel, profiles)
    dates = [game["game_date"] for game, *_ in panel]
    ids = pd.Index(data["game_id"], name="game_id")
    expected = protocol["test"]
    if (not ids.is_unique or len(ids) != expected["count"] or
            (min(dates), max(dates)) != (expected["first_date"], expected["last_date"])):
        raise ValueError("Game coverage differs from the saved 2026–27 opening panel")
    np.testing.assert_array_equal(ids, [game["game_id"] for game, *_ in panel])
    np.testing.assert_array_equal(data["home_win"], data["margin"] > 0)
    frame = pd.DataFrame({"game_date": dates, "home_win": data["home_win"]}, index=ids)
    saved = pd.read_parquet(DATA.parent / "predictions-forward.parquet").set_index("game_id", verify_integrity=True)
    pd.testing.assert_index_equal(saved.sort_index().index, ids.sort_values())
    saved = saved.loc[ids]
    np.testing.assert_array_equal(saved.game_date, dates)
    np.testing.assert_array_equal(saved.actual_margin, data["margin"])
    np.testing.assert_array_equal(saved.home_win, frame.home_win)

    models, fits, outputs = {}, {}, {}
    for name, directory in (("original", DATA.parent / "hybrid_42"), ("tanh_q", QUERY_DIR)):
        fit = json.loads((directory / "result.json").read_text())
        if (fit["data_manifest_sha256"] != manifest_hash or fit["training_seed"] != 42 or
                fit["model"] != directory.name or (name == "tanh_q" and fit["split"] != "chronological_42")):
            raise ValueError(f"Unexpected training configuration in {directory}")
        model = keras.saving.load_model(directory / "model.keras", compile=False)
        if name == "tanh_q" and model.get_layer("coplay_backbone").variant != "tanh_q":
            raise ValueError("Expected the two-layer query checkpoint")
        fits[name], models[name] = fit, model
        outputs[name] = score(model, data, ATTENTION_INPUTS)
        result = outputs[name]
        np.testing.assert_allclose(result["total_logit"], result["base_logit"] + result["correction_logit"],
                                   rtol=0, atol=1e-9)
    np.testing.assert_allclose(outputs["original"]["base_logit"], outputs["tanh_q"]["base_logit"], rtol=0, atol=1e-9)
    outputs["ridge"] = {"logit": outputs["original"]["base_logit"]}
    for name, result in outputs.items():
        logits, p_home, pick_home = outcome(result)
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits for {name}")
        if name == "original":
            np.testing.assert_array_equal(pick_home, saved.hybrid_home_win_probability > .5)
            np.testing.assert_allclose(p_home, saved.hybrid_home_win_probability, rtol=0, atol=1e-7)
        frame[name + "_correct"] = (pick_home == frame.home_win).astype(int)
        frame[name + "_loss"] = np.logaddexp(0., np.where(frame.home_win, -logits, logits))
    return frame.sort_values(["game_date", "game_id"]), measure(models, data, pool_ensemble=False), fits, protocol


def markdown(frame, attention, fits, protocol):
    train = protocol["development"]["train"]
    val = protocol["development"]["validation"]
    counts = [("Full panel", frame)]
    for start in range(0, len(frame), 90):
        end = min(start + 90, len(frame))
        counts.append((f"Games {start + 1}–{end}", frame.iloc[start:end]))
    lines = ["# 2026–27 winner accuracy through November 28", "",
             f"The {len(frame)} completed regular-season games run from {frame.game_date.iloc[0]} to "
             f"{frame.game_date.iloc[-1]}. Both hybrids use the same underlying ridge predictions. "
             "The query model adds a dense layer with ReLU to the teammate query projection and applies "
             "tanh to the final teammate queries and keys.", "",
             f"Training included {train['count']:,} games through {train['last_date']}. The {val['count']} "
             f"validation games through {val['last_date']} selected epoch {fits['original']['selected_epoch']} "
             f"for the original and epoch {fits['tanh_q']['selected_epoch']} for the query model, both at seed 42. "
             "Training, validation and evaluation use strictly previous-season player profiles. Players without one "
             "keep their minutes and receive the missing-profile vector. The hybrids also use observed court overlap. "
             "[Same split with the demo's season-end fallback](MIDSEASON_FALLBACK.md). "
             "This opening panel appeared in earlier project evaluations. The prospective confirmation window starts "
             "November 29. [Training protocol](MIDSEASON.md)", "",
             "## Winner prediction", "",
             "Each cell gives correct picks, accuracy and win log loss. Games are ordered by date and game ID. "
             "A date may appear in two consecutive 90-game blocks.", "",
             "| Period | Dates | Games | " + " | ".join(LABELS.values()) + " |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label, games in counts:
        cells = [f"{games[name+'_correct'].sum()} ({games[name+'_correct'].mean():.2%}) / "
                 f"{games[name+'_loss'].mean():.4f}" for name in LABELS]
        lines.append(f"| {label} | {games.game_date.iloc[0]} to {games.game_date.iloc[-1]} | {len(games)} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Differences on paired games", "",
              "Intervals resample whole games 4,000 times with all three checkpoints fixed. Positive accuracy "
              "and negative log-loss changes favor the first model.", "",
              "| First model minus comparison | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |",
              "| --- | ---: | ---: |"]
    for first, other in (("tanh_q", "original"), ("tanh_q", "ridge"), ("original", "ridge")):
        delta = np.column_stack([frame[first + suffix] - frame[other + suffix] for suffix in ("_correct", "_loss")])
        intervals = clustered_intervals(frame.index, delta, draws=4000)["intervals"]
        a, b = np.array(intervals["accuracy"]) * 100
        c, d = intervals["log_loss"]
        acc, loss = delta.mean(axis=0)
        lines.append(f"| {LABELS[first]} minus {LABELS[other]} | {100*acc:+.2f} ({a:+.2f}, {b:+.2f}) "
                     f"| {loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Teammate attention", "",
              "Each row represents one active player in one head with at least two eligible players. Both teams count.", "",
              "| Model | Player–head rows | Mean largest weight | Rows assigning over 99% to one player |",
              "| --- | ---: | ---: | ---: |"]
    for name, stages in attention.items():
        stats = stages["teammate"]
        lines.append(f"| {LABELS[name]} | {stats['head_rows']:,} | {stats['mean_top_weight']:.2%} | "
                     f"{stats['rows_over_99pct']:.2%} |")
    lines += ["", "## Reproduction", "",
              "From the repository root, use the environment and prepared data in [the training protocol](MIDSEASON.md#reproduce).", "",
              "```sh", ".venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model hybrid_42",
              ".venv/bin/python -m experiments.whole_game_capacity.teammate_projection_fit --split chronological_42 --variant tanh_q",
              ".venv/bin/python -m experiments.whole_game_capacity.tanh_query_season_report", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    Path(__file__).with_name("TANH_QUERY_2026_27.md").write_text(markdown(*score_panel()))
