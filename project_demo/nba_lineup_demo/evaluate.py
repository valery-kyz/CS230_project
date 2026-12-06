"""Compare frozen models on the same prepared game IDs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import load_bundle, outcome


def evaluate(run_dir, split="test"):
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    data_dir = run_dir / run["data_dir"]

    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    game_ids, labels = arrays["game_id"], arrays["home_win"].astype(bool)
    target_margin = arrays["margin"]

    result = {
        "split": split, "games": len(game_ids), "split_strategy": run["split_strategy"],
        "source": run["source"], "raw_directory": run["raw_directory"],
        "excluded_games": len(run["exclusions"]), "models": {},
    }
    result.update({key: run[key] for key in ("profile_timing", "training_seasons") if key in run})

    for model_id in run["model_ids"]:
        bundle = load_bundle(run_dir / model_id)
        keys = bundle.schema["input_shapes"]

        # Score in batches to limit memory use.
        batches = [
            bundle.score_batch({name: arrays[name][start:start + 256] for name in keys})
            for start in range(0, len(game_ids), 256)
        ]
        scores = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
        logits, probabilities, winners = outcome(scores)

        # Evaluate all models on the same recorded results.
        metrics = {
            "winner_accuracy": float(np.mean(winners == labels)),
            "win_log_loss": float(np.mean(np.logaddexp(0, np.where(labels, -logits, logits)))),
        }
        if model_id == "ridge":
            metrics["margin_mae"] = float(np.mean(np.abs(scores["margin"] - target_margin)))
        result["models"][model_id] = metrics

        predictions = pd.DataFrame({
            "game_id": game_ids, "home_win": labels, "actual_margin": target_margin,
            "home_win_probability": probabilities, "predicted_winner": np.where(winners, "home", "away"),
            **scores,
        })
        predictions.to_parquet(run_dir / model_id / f"predictions-{split}.parquet", index=False)

    (run_dir / f"metrics-{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
