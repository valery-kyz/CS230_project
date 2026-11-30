"""Probe overlap mixtures on validation games with all checkpoint weights frozen."""

from pathlib import Path
from unittest.mock import patch

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import archived_predictions, metrics, read_partition, score
from .analyze import attention_rows, summarize_attention
from .replicate import REPLICATION


def probe(model, data, fraction):
    teammate = model.get_layer("coplay_backbone").teammate
    with patch.object(teammate, "overlap_weight_fraction", fraction):
        scores = score(model, data, ATTENTION_INPUTS)
        row_stats = summarize_attention(*attention_rows(model, data))
    return scores, row_stats


def main():
    results = {}
    for seed in (45, 46, 47):
        base = REPLICATION / f"split_{seed}"
        run = base / f"training_{seed}"
        model = keras.saving.load_model(run / "original/model.keras", compile=False)
        data = read_partition(base / "data", "validation", ATTENTION_INPUTS)
        saved = archived_predictions(run, "original", "validation", data)
        results[seed] = {}
        for fraction in (0., .05, .1, .2):
            scores, stats = probe(model, data, fraction)
            if fraction == 0.:
                np.testing.assert_allclose(saved.total_logit, scores["total_logit"], rtol=0, atol=1e-6)
            results[seed][fraction] = {
                **metrics(scores, data["home_win"]), "mean_top_weight": stats["mean_top_weight"],
                "no_incoming_weight": stats["no_incoming_weight"], "active_appearances": stats["player_appearances"],
            }
    _write_json(Path(__file__).with_name("blend_validation.json"), results)


if __name__ == "__main__":
    main()
