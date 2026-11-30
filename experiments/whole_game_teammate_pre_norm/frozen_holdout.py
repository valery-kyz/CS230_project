"""Replay the shared-time blend on held-out games with frozen original checkpoints."""

from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import read_partition
from ..whole_game_training_seasons.report import clustered_intervals
from .blend_probe import probe
from .forward import build_panel, load_panel
from .replicate import REPLICATION


FRACTIONS = (0., .05, .10, .20)


def other_teammate_coverage(model, data, fractions):
    """Count active players receiving >=1% from a different player in any head."""
    counts = {fraction: np.zeros(len(data["game_id"]), dtype=int) for fraction in fractions}
    for start in range(0, len(data["game_id"]), 64):
        inputs = {key: data[key][start:start + 64] for key in ATTENTION_INPUTS}
        details = inspect_attention(model, inputs)
        for side in ("home", "away"):
            direction = details[f"{side}_teammate"]
            weights = np.asarray(direction["attention_weights"])
            mask = np.asarray(direction["pair_mask"])
            seconds = np.where(mask, inputs[f"{side}_coplay"], 0.)
            total = seconds.sum(axis=-1, keepdims=True)
            time_share = seconds / np.where(total > 0, total, 1.)
            other = mask & ~np.eye(mask.shape[-1], dtype=bool)
            for fraction in fractions:
                blended = (1 - fraction) * weights + fraction * time_share[:, None]
                # A 5% blend can give exactly 1% to a full-shift teammate.
                received = np.any((blended >= .01 - 1e-8) & other[:, None], axis=(1, 2))
                counts[fraction][start:start + len(received)] += received.sum(axis=1)
    return counts


def compare(model, data, archive=None, fractions=FRACTIONS):
    games = pd.Index(data["game_id"], name="game_id")
    labels = np.asarray(data["home_win"], dtype=bool)
    if archive is not None:
        baseline = pd.read_parquet(archive).set_index("game_id", verify_integrity=True).loc[games]
        np.testing.assert_array_equal(labels, baseline.home_win)
    frames, attention = {}, {}
    coverage = other_teammate_coverage(model, data, fractions)
    for fraction in fractions:
        scores, attention[fraction] = probe(model, data, fraction)
        logits, probabilities, winners = outcome(scores)
        if fraction == 0 and archive is not None:
            np.testing.assert_allclose(logits, baseline.total_logit, atol=1e-6, rtol=0)
        frames[fraction] = pd.DataFrame({
            "accuracy": (winners == labels).astype(float),
            "log_loss": np.logaddexp(0, np.where(labels, -logits, logits)),
            "home_win_probability": probabilities,
            "players_covered": coverage[fraction],
            "active_players": (data["home_weights"] > 0).sum(1) + (data["away_weights"] > 0).sum(1),
        }, index=games)
    return frames, attention


def summarize_fixed(runs, fractions):
    original = pd.concat([frames[0] for frames, _ in runs])
    result = {}
    for fraction in fractions:
        frame = pd.concat([frames[fraction] for frames, _ in runs])
        changes = frame - original
        stats = pd.DataFrame([attention[fraction] for _, attention in runs])
        result[fraction] = {
            "predictions": len(frame),
            "unique_games": int(frame.index.nunique()),
            **frame[["accuracy", "log_loss"]].mean().to_dict(),
            "correct_to_wrong": int((changes.accuracy < 0).sum()),
            "wrong_to_correct": int((changes.accuracy > 0).sum()),
            "mean_absolute_probability_change": float(changes.home_win_probability.abs().mean()),
            "mean_top_weight": float(np.average(stats.mean_top_weight, weights=stats.multi_key_head_rows)),
            "rows_over_99pct": float(np.average(stats.rows_over_99pct, weights=stats.multi_key_head_rows)),
            "no_incoming_weight": int(stats.no_incoming_weight.sum()),
            "received_1pct_from_another_player": int(frame.players_covered.sum()),
            "player_appearances": int(stats.player_appearances.sum()),
        }
        if fraction:
            deltas = changes[["accuracy", "log_loss"]]
            result[fraction]["change_from_original"] = deltas.mean().to_dict()
            result[fraction]["paired_bootstrap"] = clustered_intervals(frame.index, deltas.to_numpy(), draws=4000)
    return result


def summarize(runs):
    result = summarize_fixed(runs, FRACTIONS)
    original = pd.concat([frames[0] for frames, _ in runs])
    # Select an entire forward pass using only the two models' pre-outcome probabilities.
    ten_percent = pd.concat([frames[.10] for frames, _ in runs])
    agree = (ten_percent.home_win_probability > .5) == (original.home_win_probability > .5)
    selected = ten_percent.where(agree, original, axis="index")
    np.testing.assert_array_equal(selected.accuracy, original.accuracy)
    deltas = selected[["accuracy", "log_loss"]] - original[["accuracy", "log_loss"]]
    result["10pct_when_winners_agree"] = {
        "predictions": len(selected), "used_10pct": int(agree.sum()),
        **selected[["accuracy", "log_loss"]].mean().to_dict(),
        "received_1pct_from_another_player": int(selected.players_covered.sum()),
        "player_appearances": int(selected.active_players.sum()),
        "paired_bootstrap": clustered_intervals(selected.index, deltas.to_numpy(), draws=4000),
    }
    return result


def main():
    panel = load_panel()
    runs = {"test": [], "forward": []}
    for seed in (45, 46, 47):
        split = REPLICATION / f"split_{seed}"
        directory = split / f"training_{seed}/original"
        model = keras.saving.load_model(directory / "model.keras", compile=False)
        data_dir = split / "data"
        test = read_partition(data_dir, "test", ATTENTION_INPUTS)
        forward, _ = build_panel(data_dir, *panel)
        for name, data in (("test", test), ("forward", forward)):
            runs[name].append(compare(model, data, directory / f"predictions-{name}.parquet"))
    _write_json(Path(__file__).with_name("frozen_holdout.json"), {name: summarize(group) for name, group in runs.items()})


if __name__ == "__main__":
    main()
