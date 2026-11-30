"""Select the auxiliary weight on validation, then evaluate the two game models."""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import evaluate, read_partition
from ..whole_game_score_initialization.analyze import METRICS, read_predictions
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_teammate_pre_norm.replication_report import paired_deltas
from ..whole_game_training_seasons.report import clustered_intervals
from .assists import benchmarks, head_scores, history_table, masks, score_recipients
from .labels import TARGETS, dense_labels
from .run import REPLICATION, SEEDS, WEIGHTS, directory


def main():
    validations = {w: [json.loads((directory(s, w) / "validation.json").read_text()) for s in SEEDS] for w in WEIGHTS}
    weight = min(WEIGHTS, key=lambda w: np.mean([r["win_log_loss"] for r in validations[w]]))
    panel = load_panel()
    forward_roster = pd.DataFrame(
        [(game["game_id"], side, slot, pid) for game, home, away, _ in panel[0]
         for side, team in (("home", home), ("away", away)) for slot, pid in enumerate(team.player_id)],
        columns=["game_id", "side", "slot", "player_id"])
    forward_dates = pd.to_datetime(pd.Series({g["game_id"]: g["game_date"] for g, *_ in panel[0]}))
    pairs = pd.read_parquet(TARGETS / "pairs.parquet")
    audit = pd.read_parquet(TARGETS / "audit.parquet").set_index("game_id")
    results, changes = {}, {k: [] for k in ("validation", "test", "forward")}
    receiver_validation = {candidate: {} for candidate in WEIGHTS}
    for seed in SEEDS:
        root = REPLICATION / f"split_{seed}"
        data_dir = root / "data"
        game_index = pd.read_parquet(data_dir / "games.parquet")
        game_index["game_date"] = pd.to_datetime(game_index.game_date)
        dates = game_index.set_index("game_id").game_date
        roster = pd.read_parquet(data_dir / "rosters.parquet")
        past = history_table(pairs, game_index.query("partition == 'train'"))
        paths = {"original": root / f"training_{seed}/original", "model2": directory(seed, weight)}
        models = {k: keras.saving.load_model(p / "model.keras", compile=False) for k, p in paths.items()}
        results[seed] = {}
        for split in changes:
            if split == "forward":
                data, _ = build_panel(data_dir, *panel)
                slots, days = forward_roster, forward_dates
            else:
                data = read_partition(data_dir, split, ATTENTION_INPUTS)
                slots, days = roster, dates
            ids = data["game_id"]
            counts = dense_labels(data, slots, pairs)
            _, eligible, nonself = masks(data)
            result = {"games": len(ids), "official_assists": int(audit.loc[ids, "official"].sum()),
                      "mapped_assists": int(audit.loc[ids, "reconciled"].sum()), "labeled_assists": int(counts.sum()),
                      "receivers": benchmarks(data, counts, slots, days, past), "win": {}, "all_heads": {}}
            preds = {}
            for name, path in paths.items():
                out = path / f"predictions-{split}.parquet"
                if not out.is_file() or (name == "model2" and split != "validation"):
                    evaluate(models[name], data, out, ATTENTION_INPUTS)
                pred = read_predictions(out)
                np.testing.assert_array_equal(pred.loc[ids].home_win, data["home_win"])
                preds[name] = pred
                result["win"][name] = pred[list(METRICS)].mean().to_dict()
                scores = head_scores(models[name], data)
                all_heads = [score_recipients(scores[:, :, h], eligible, counts) for h in range(scores.shape[2])]
                result["all_heads"][name] = all_heads
                result["receivers"][name] = score_recipients(scores[:, :, 0], nonself, counts)
            if split == "validation":
                receiver_validation[weight][seed] = result["receivers"]["model2"]
                for candidate in WEIGHTS:
                    if candidate != weight:
                        other = keras.saving.load_model(directory(seed, candidate) / "model.keras", compile=False)
                        scores = head_scores(other, data)[:, :, 0]
                        receiver_validation[candidate][seed] = score_recipients(scores, nonself, counts)
            changes[split].append(paired_deltas(preds["original"], preds["model2"]))
            results[seed][split] = result
    summary = {}
    for split, frames in changes.items():
        delta = pd.concat(frames)
        sections = [row[split] for row in results.values()]
        summary[split] = {
            "mean_win": {arm: pd.DataFrame([s["win"][arm] for s in sections]).mean().to_dict() for arm in paths},
            "mean_recipient": {arm: {k: float(np.average([s["receivers"][arm][k] for s in sections],
                                        weights=[s["labeled_assists"] for s in sections])) for k in ("top1", "log_loss")}
                               for arm in sections[0]["receivers"]},
            "model2_raw_heads": [pd.DataFrame([s["all_heads"]["model2"][i] for s in sections]).mean().to_dict()
                                 for i in range(4)],
            "model2_minus_original": delta.mean().to_dict(),
            "paired_95pct": clustered_intervals(delta.index.to_numpy(), delta.to_numpy(), draws=4000),
        }
    _write_json(Path(__file__).with_name("results.json"), dict(selected_weight=weight, validation_candidates=validations,
                receiver_validation=receiver_validation, summary=summary, per_seed=results))


if __name__ == "__main__":
    main()
