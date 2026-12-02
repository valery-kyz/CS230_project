"""Package the final five-fit model and 100 held-out games for a TA demo.

Run from project_demo/::

    python -m nba_lineup_demo.report_export --source-repo .. --output artifacts/model_demo
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .models.coplay import ATTENTION_INPUTS


SEASON = "2026-27"
SEEDS = (42, 142, 242, 342, 442)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export(source_repo, output_dir):
    source_repo, output_dir = Path(source_repo).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Choose an unused output directory: {output_dir}")

    artifacts = source_repo / "experiments/whole_game_capacity/artifacts"
    data = artifacts / "opening_asof" / SEASON / "data"
    fits = artifacts / "opening_forward_ridge" / SEASON
    data_manifest = json.loads((data / "manifest.json").read_text())
    width, names = data_manifest["roster_width"], data_manifest["feature_names"]
    shapes = {"home": [width, len(names)], "away": [width, len(names)],
              "home_weights": [width], "away_weights": [width],
              **{key: [width, width] for key in ("home_coplay", "away_coplay", "cross_coplay")}}

    ridge = fits / "ridge"
    ridge_info = json.loads((ridge / "result.json").read_text())
    data_hash = digest(data / "manifest.json")
    if ridge_info["data_manifest_sha256"] != data_hash:
        raise ValueError("Ridge model and prepared data do not match")
    ridge_hash = digest(ridge / "model.keras")
    offsets_hash = digest(ridge / "offsets.parquet")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        bundle = Path(temporary) / output_dir.name
        models = bundle / "models"
        examples = bundle / "examples"
        models.mkdir(parents=True)
        examples.mkdir()

        member_paths = []
        for seed in SEEDS:
            run = "forward" if seed == 42 else f"forward_seed_{seed}"
            fit = fits / run / "original"
            info = json.loads((fit / "result.json").read_text())
            protocol = info["protocol"]
            if (info["model"] != "original" or info["training_seed"] != seed
                    or info["data_manifest_sha256"] != data_hash
                    or protocol["ridge_offsets"] != "forward"
                    or protocol["forward_model_sha256"] != ridge_hash
                    or protocol["forward_offsets_sha256"] != offsets_hash):
                raise ValueError(f"Unexpected checkpoint: {fit}")
            name = f"fit_{seed}.keras"
            shutil.copy2(fit / "model.keras", models / name)
            member_paths.append(f"models/{name}")

        shutil.copy2(data / "manifest.json", bundle / "data_manifest.json")
        shutil.copy2(data / "preprocessing.json", bundle / "preprocessing.json")
        games = pd.read_parquet(
            source_repo / "project/data/raw_2026_27/boxscores/player_game_games.parquet",
            columns=("game_id", "game_date", "home_team_abbr", "away_team_abbr",
                     "pbp_final_home", "pbp_final_away"),
        ).set_index("game_id", verify_integrity=True)
        with np.load(data / "test.npz", allow_pickle=False) as test:
            if len(test["game_id"]) < 100:
                raise ValueError("Expected at least 100 held-out games")
            with (examples / "answers.csv").open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("file", "game_id", "date", "matchup", "margin", "home_win"))
                for index in range(100):
                    game_id = str(test["game_id"][index])
                    game = games.loc[game_id]
                    margin = int(test["margin"][index])
                    if game.pbp_final_home - game.pbp_final_away != margin:
                        raise ValueError(f"Game score mismatch: {game_id}")
                    inputs = {key: test[key][index] for key in ATTENTION_INPUTS}
                    for key, values in inputs.items():
                        if values.shape != tuple(shapes[key]) or not np.isfinite(values).all():
                            raise ValueError(f"Invalid {key} for game {game_id}")
                    filename = f"{index + 1:03d}.npz"
                    np.savez_compressed(examples / filename, **inputs)
                    writer.writerow((filename, game_id, pd.Timestamp(game.game_date).date().isoformat(),
                                     f"{game.away_team_abbr} at {game.home_team_abbr}", margin,
                                     int(test["home_win"][index])))

        manifest = {"input_shapes": shapes, "members": member_paths,
                    "examples": "examples", "answers": "examples/answers.csv"}
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(output_dir)
    print(f"Exported five models and 100 examples to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source_repo, args.output)


if __name__ == "__main__":
    main()
