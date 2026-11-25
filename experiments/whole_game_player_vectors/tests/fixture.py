import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.whole_game_player_vectors import data


def make_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True)
    names = [f"feature_{i}" for i in range(507)]
    (directory/"feature_manifest.json").write_text(json.dumps(dict(feature_count=507,
        feature_names=names, feature_timing="same_season_final")))
    (directory/"preprocessing.json").write_text(json.dumps(dict(feature_names=names)))
    (directory/"training_profile_keys.json").write_text("[]")
    counts = dict(train=6, dev=3, test=3)
    (directory/"split_manifest.json").write_text(json.dumps(dict(protocol="random_game_permutation",
        sample_unit="game", seed=42, split_game_counts=counts)))
    order, start, slots = np.random.default_rng(42).permutation(12), 0, []
    for split, count in counts.items():
        indices = order[start:start+count]
        audit, features = [], {}
        for side in ("home", "away"):
            features[side] = np.zeros((count, 7, 507), np.float32)
            weights = np.array([48, 48, 42, 42, 30, 30], np.float32)/240 if side == "home" else np.full(6, 1/6, np.float32)
            features[side+"_weights"] = np.zeros((count, 7), np.float32)
            features[side+"_weights"][:, :6] = weights
        for row, source in enumerate(indices):
            home = 100+int(source)
            away = home-10 if source%2 == 0 else home+7
            game = f"game-{source}"
            audit.append(dict(game_id=game, array_index=row, split=split, source_cohort_index=int(source),
                home_team_id=100, away_team_id=200, home_points=home, away_points=away,
                pbp_final_home=home, pbp_final_away=away, game_minutes=48., overtime_periods=0))
            for side in ("home", "away"):
                features[side][row, :6] = np.random.default_rng(source+(20 if side == "away" else 0)).normal(size=(6, 507)).astype(np.float32)
                for slot in range(6):
                    player = slot+1+(6 if side == "away" else 0)
                    if split == "dev" and side == "away" and row == 0 and slot == 5:
                        player = 13
                    share = float(features[side+"_weights"][row, slot])
                    minute = ([48, 48, 42, 42, 30, 30][slot] if side == "home" else 40.)
                    slots.append(dict(game_id=game, split=split, array_index=row, side=side, slot=slot,
                        player_id=player, team_id=100 if side == "home" else 200, minutes=minute, minute_share=share))
        frame = pd.DataFrame(audit)
        features["score"] = (frame.home_points-frame.away_points).to_numpy(np.float32)
        frame.to_parquet(directory/f"{split}_audit.parquet", index=False)
        np.savez(directory/f"{split}.npz", **features)
        start += count
    pd.DataFrame(slots).to_parquet(directory/"player_minutes_audit.parquet", index=False)
    files = ["preprocessing.json", "training_profile_keys.json", *[f"{split}{suffix}" for split in counts
             for suffix in (".npz", "_audit.parquet")]]
    (directory/"config.json").write_text(json.dumps(dict(output_sha256={name:data.file_hash(directory/name) for name in files})))
    return directory
