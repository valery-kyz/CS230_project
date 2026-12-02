"""Export the saved final-report fits and prepared games for portable replay.

Run from project_demo/ with::

    python -m nba_lineup_demo.report_export --source-repo .. --output artifacts/reproduction_copy

This copies existing checkpoints. It does not fit or retrain a model.
"""

import argparse
import csv
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .models.coplay import ATTENTION_INPUTS


HISTORICAL = ("2023-24", "2024-25", "2025-26")
FINAL = "2026-27"
SEEDS = (42, 142, 242, 342, 442)
NEXT_SEASONS = dict(zip(HISTORICAL, ("2024-25", "2025-26", FINAL), strict=True))
PANEL_KEYS = (*ATTENTION_INPUTS, "game_id", "margin", "home_win")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def copy_file(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def relative(path, root):
    return path.relative_to(root).as_posix()


def checked_panel(arrays, input_shapes):
    """Keep only model inputs and outcome fields, checking the archived schema."""
    panel = {key: np.asarray(arrays[key]) for key in PANEL_KEYS}
    count = len(panel["game_id"])
    if count == 0 or len(np.unique(panel["game_id"])) != count:
        raise ValueError("Expected a nonempty panel with unique game IDs")
    if not np.array_equal(panel["margin"] > 0, panel["home_win"].astype(bool)):
        raise ValueError("Win labels disagree with score margins")
    for name in ATTENTION_INPUTS:
        values = panel[name]
        if values.shape != (count, *input_shapes[name]) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected shape or nonfinite values for {name}")
    return panel


def write_panel(destination, arrays, input_shapes):
    panel = checked_panel(arrays, input_shapes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **panel)
    return panel


def source_panel(path, destination, input_shapes):
    with np.load(path, allow_pickle=False) as arrays:
        return write_panel(destination, arrays, input_shapes)


def export_models(destination, data, fit_dir):
    """Copy the five original fits and their shared frozen Ridge baseline."""
    data_hash = digest(data / "manifest.json")
    ridge_dir = fit_dir / "ridge"
    ridge_model = ridge_dir / "model.keras"
    ridge_info = json.loads((ridge_dir / "result.json").read_text())
    if ridge_info["data_manifest_sha256"] != data_hash:
        raise ValueError(f"Ridge and prepared data differ: {fit_dir}")
    ridge_out = destination / "ridge.keras"
    copy_file(ridge_model, ridge_out)
    copy_file(ridge_dir / "result.json", destination / "ridge.result.json")
    ridge_hash = digest(ridge_model)
    offsets_hash = digest(ridge_dir / "offsets.parquet")
    members = []
    for seed in SEEDS:
        run = "forward" if seed == 42 else f"forward_seed_{seed}"
        folder = fit_dir / run / "original"
        info = json.loads((folder / "result.json").read_text())
        protocol = info["protocol"]
        if (info["model"] != "original" or info["training_seed"] != seed
                or info["data_manifest_sha256"] != data_hash
                or protocol["ridge_offsets"] != "forward"
                or protocol["forward_model_sha256"] != ridge_hash
                or protocol["forward_offsets_sha256"] != offsets_hash):
            raise ValueError(f"Checkpoint provenance differs: {folder}")
        model_out = destination / f"fit_{seed}.keras"
        copy_file(folder / "model.keras", model_out)
        copy_file(folder / "result.json", destination / f"fit_{seed}.result.json")
        copy_file(folder / "history.json", destination / f"fit_{seed}.history.json")
        members.append(model_out)
    return ridge_out, members


def export_next_seasons(source, output, folds, input_shapes):
    """Rebuild the three opening panels with each earlier fold's scaler."""
    sys.path.insert(0, str(source))
    from experiments.whole_game_capacity import next_season_opening as openings
    from nba_lineup_demo.data.profiles import load_feature_plan

    if not Path(openings.__file__).resolve().is_relative_to(source):
        raise ValueError("Imported experiment code from a different source repository")
    historical_games = pd.read_parquet(openings.SOURCE / "games.parquet").sort_values(
        ["game_date", "game_id"]
    )
    historical_roster = pd.read_parquet(openings.SOURCE / "rosters.parquet")
    descriptors = json.loads((openings.SOURCE / "manifest.json").read_text())[
        "profile_feature_descriptors"
    ]
    plan = load_feature_plan()
    history = openings.sources(descriptors, plan)
    for season, next_label in NEXT_SEASONS.items():
        data = openings.FULL_HISTORY_ROOT / "asof" / season / "data"
        if next_label == FINAL:
            games, roster, original = openings.current_test(data)
        else:
            games, roster, original = openings.historical_test(
                next_label, historical_games, historical_roster
            )
        panel = openings.opening_inputs(data, games, roster, original, history, plan)
        target = output / "folds" / season / "next_season.npz"
        write_panel(target, panel, input_shapes)
        folds[season]["next_season"] = relative(target, output)
        folds[season]["next_label"] = next_label


def export_examples(output, panel, input_shapes, source):
    """Write 100 outcome-free game files and a short game index."""
    if len(panel["game_id"]) < 100:
        raise ValueError("The final opening needs at least 100 held-out games")
    games = pd.read_parquet(
        source / "project/data/raw_2026_27/boxscores/player_game_games.parquet",
        columns=("game_id", "game_date", "home_team_abbr", "away_team_abbr",
                 "pbp_final_home", "pbp_final_away"),
    ).set_index("game_id", verify_integrity=True)
    folder = output / "examples"
    folder.mkdir()
    with (folder / "answers.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("file", "game_id", "date", "matchup", "margin", "home_win"))
        for index in range(100):
            filename = f"{index + 1:03d}.npz"
            game_id = str(panel["game_id"][index])
            game = games.loc[game_id]
            if game.pbp_final_home - game.pbp_final_away != panel["margin"][index]:
                raise ValueError(f"Game index and model inputs differ for {game_id}")
            values = {name: panel[name][index] for name in ATTENTION_INPUTS}
            for name, value in values.items():
                if value.shape != tuple(input_shapes[name]):
                    raise ValueError(f"Invalid example shape for {name}")
            np.savez_compressed(folder / filename, **values)
            writer.writerow((filename, game_id, pd.Timestamp(game.game_date).date().isoformat(),
                             f"{game.away_team_abbr} at {game.home_team_abbr}",
                             panel["margin"][index].item(),
                             int(panel["home_win"][index])))
    return relative(folder, output)


def export(source, output):
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    artifacts = source / "experiments/whole_game_capacity/artifacts"
    if not artifacts.is_dir():
        raise FileNotFoundError(artifacts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        work = Path(temporary) / output.name
        work.mkdir()
        folds = {}
        input_shapes = None
        feature_names = None
        final_panel = None
        for season in (*HISTORICAL, FINAL):
            data = (artifacts / "same_season_full_history/asof" / season / "data"
                    if season in HISTORICAL else artifacts / "opening_asof" / season / "data")
            fits = (artifacts / "same_season_full_history/fits" / season
                    if season in HISTORICAL else artifacts / "opening_forward_ridge" / season)
            archived = json.loads((data / "manifest.json").read_text())
            names = archived["feature_names"]
            shapes = {
                "home": [archived["roster_width"], len(names)],
                "away": [archived["roster_width"], len(names)],
                "home_weights": [archived["roster_width"]],
                "away_weights": [archived["roster_width"]],
                "home_coplay": [archived["roster_width"], archived["roster_width"]],
                "away_coplay": [archived["roster_width"], archived["roster_width"]],
                "cross_coplay": [archived["roster_width"], archived["roster_width"]],
            }
            if input_shapes is None:
                input_shapes, feature_names = shapes, names
            elif shapes != input_shapes or names != feature_names:
                raise ValueError(f"Feature schema differs for {season}")
            fold_dir = work / "folds" / season
            ridge_model, members = export_models(fold_dir, data, fits)
            entry = {"ridge": relative(ridge_model, work),
                     "members": [relative(path, work) for path in members]}
            for name in ("preprocessing.json", "manifest.json"):
                destination = fold_dir / name
                copy_file(data / name, destination)
                entry["preprocessing" if name.startswith("preprocessing") else "manifest"] = relative(
                    destination, work
                )
            validation = fold_dir / "validation.npz"
            source_panel(data / "validation.npz", validation, input_shapes)
            entry["validation"] = relative(validation, work)
            test = fold_dir / ("same_season.npz" if season in HISTORICAL else "next_season.npz")
            panel = source_panel(data / "test.npz", test, input_shapes)
            if season in HISTORICAL:
                entry["same_season"] = relative(test, work)
            else:
                entry["next_season"] = relative(test, work)
                entry["next_label"] = FINAL
                final_panel = panel
            folds[season] = entry
        # The archived opening helper resolves one raw snapshot from the repo root.
        with chdir(source):
            export_next_seasons(source, work, folds, input_shapes)
        examples = export_examples(work, final_panel, input_shapes, source)
        manifest = {"input_shapes": input_shapes, "feature_names": feature_names,
                    "folds": folds, "examples": examples, "examples_fold": FINAL,
                    "answers": f"{examples}/answers.csv",
                    "input_note": "Prepared player vectors; court minutes and co-play are observed game totals."}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        work.rename(output)
    print(f"Exported {len(folds)} folds and 100 examples to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source_repo, args.output)


if __name__ == "__main__":
    main()
