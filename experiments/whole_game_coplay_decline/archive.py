"""Pair opening-night forecasts with archived retrospective predictions."""

from pathlib import Path

import numpy as np

from experiments.whole_game_training_seasons.pooling_report import load_predictions
from experiments.whole_game_training_seasons.report import METRICS, clustered_intervals
from model.common import write_json


ROOT = Path(__file__).resolve().parents[1]
OPENING = ROOT / "whole_game_opening_profiles" / "outputs" / "matched"
STANDALONE = ROOT / "whole_game_standalone_identity" / "outputs" / "matched"
HYBRID = ROOT / "whole_game_identity_ablation" / "outputs"


def game_metrics(logits, target):
    winner = target > 0
    return np.column_stack(((logits > 0) == winner, np.logaddexp(0., logits) - winner * logits))


def compare(output, seeds):
    summary = {}
    for protocol in ("chronological", "shuffled"):
        residual = HYBRID / (protocol if protocol == "chronological" else "shuffled_player_8d")
        sources = {"ridge": (residual, "ridge"), "standalone": (STANDALONE / protocol, "baseline"),
                   "hybrid": (residual, "baseline")}
        summary[protocol] = {}
        for arm, (old_dir, old_key) in sources.items():
            matched_ids, forecasts, retrospective, matched_per_seed = [], [], [], {}
            for seed in seeds:
                new, new_scores = load_predictions(OPENING / protocol / f"seed_{seed}", "test", arm)
                old, old_scores = load_predictions(old_dir / f"seed_{seed}", "test", old_key)
                ids, current_rows, old_rows = np.intersect1d(new[0], old[0], return_indices=True)
                if not len(ids) or (protocol == "chronological" and not len(ids) == len(new[0]) == len(old[0])):
                    raise ValueError(f"Unexpected matched test cohort for {protocol} {arm} {seed}")
                for present, archived in zip(new[1:], old[1:]):
                    np.testing.assert_array_equal(present[current_rows], archived[old_rows])
                target = new[2][current_rows]
                matched_ids.append(ids)
                matched_per_seed[str(seed)] = len(ids)
                forecasts.append(game_metrics(new_scores[current_rows], target))
                retrospective.append(game_metrics(old_scores[old_rows], target))
            ids = np.concatenate(matched_ids)
            new, old = np.concatenate(forecasts), np.concatenate(retrospective)
            delta = new - old
            summary[protocol][arm] = dict(
                unique_games=len(np.unique(ids)), seed_game_predictions=len(ids), matches_by_seed=matched_per_seed,
                earlier=dict(zip(METRICS, old.mean(axis=0).tolist())),
                opening=dict(zip(METRICS, new.mean(axis=0).tolist())),
                change=dict(zip(METRICS, delta.mean(axis=0).tolist())),
                paired=clustered_intervals(ids, delta),
            )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "archive_comparison.json", summary)
    return summary
