"""Build retrospective season-end profile variants from a frozen demo split."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from project_demo.nba_lineup_demo.data.profiles import (
    HAS_PROFILE, MISSING_FRACTION, PROFILE_KEYS, clean_profile_rows, load_feature_plan, transform,
)
from project_demo.nba_lineup_demo.seasons import GAME_SEASONS


ROOT = Path(__file__).resolve().parents[2]
PROFILE_SOURCES = (
    (ROOT / "project/data/raw_9seasons/profiles", GAME_SEASONS[:-1]),
    (ROOT / "project/data/raw_6seasons/profiles", GAME_SEASONS[-1:]),
)


def load_current_profiles(plan):
    """Read the completed regular-season snapshots for the nine game seasons."""
    frames = []
    for directory, seasons in PROFILE_SOURCES:
        table = pd.read_parquet(directory / "profiles.parquet", filters=[
            ("season", "in", list(seasons)), ("season_type", "==", "Regular Season"),
        ])
        if set(table.season) != set(seasons) or table.duplicated(PROFILE_KEYS).any():
            raise ValueError(f"Missing or duplicate regular-season profiles in {directory}")
        descriptors = json.loads((directory / "feature_manifest.json").read_text())["features"]
        cleaned = pd.DataFrame(clean_profile_rows(table, plan, descriptors), columns=plan["feature_names"])
        substantive = cleaned.drop(columns=[HAS_PROFILE, MISSING_FRACTION])
        usable = substantive.notna().any(axis=1)
        frames.append(pd.concat([table[PROFILE_KEYS].reset_index(drop=True), cleaned], axis=1).loc[usable])
    return pd.concat(frames, ignore_index=True)


def prepare(source, output, *, replace_all=False):
    """Replace missing or all active profiles using the original fitted transform."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the opening-only artifacts")
    manifest = json.loads((source / "manifest.json").read_text())
    state = json.loads((source / "preprocessing.json").read_text())
    plan = load_feature_plan()
    names = plan["feature_names"]
    if not names == manifest["feature_names"] == state["feature_names"]:
        raise ValueError("Profile columns must match the opening-only run")

    games = pd.read_parquet(source / "games.parquet")
    roster = pd.read_parquet(source / "rosters.parquet")
    opening_profiles = pd.read_parquet(source / "profiles.parquet")
    current_profiles = load_current_profiles(plan)
    roster_columns = list(roster.columns)
    roster = roster.merge(games[["game_id", "season", "partition", "row"]],
                          on="game_id", how="left", validate="many_to_one")
    requested_opening = pd.MultiIndex.from_frame(roster[["profile_season", "profile_season_type", "player_id"]])
    has_opening = requested_opening.isin(pd.MultiIndex.from_frame(opening_profiles[PROFILE_KEYS]))
    requested_current = pd.MultiIndex.from_arrays([roster.season, roster.profile_season_type, roster.player_id])
    current_rows = pd.MultiIndex.from_frame(current_profiles[PROFILE_KEYS]).get_indexer(requested_current)
    use_opening = has_opening & (not replace_all)
    use_current = ~use_opening & (current_rows >= 0)
    current_origin = "season_end" if replace_all else "season_end_fill"
    roster["profile_origin"] = np.select([use_opening, use_current], ["opening", current_origin],
                                         default="imputed")
    current_season_lookup = ~use_opening if replace_all else use_current
    roster.loc[current_season_lookup, "profile_season"] = roster.loc[current_season_lookup, "season"]
    roster["had_opening_profile"] = has_opening
    roster["current_profile_row"] = current_rows
    fallback = clean_profile_rows([None], plan, manifest["profile_feature_descriptors"])
    normalized = transform(np.vstack([current_profiles[names].to_numpy(dtype=np.float32), fallback]), state)
    flag = names.index(HAS_PROFILE)

    policy = ("Use the completed current regular season for all active players when available."
              if replace_all else "Missing opening profiles use the completed current regular season when available.")
    audit = {"policy": policy,
             "retrospective": True, "opening_only_data": str(source), "preprocessing": "frozen from opening-only run",
             "partitions": {}}
    manifest["source"] = ("nba_current_regular_season_final" if replace_all
                          else "nba_opening_profiles_with_season_end_fill")
    manifest["season_end" if replace_all else "season_end_fill"] = audit
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".season-end-fill-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for split, detail in manifest["partitions"].items():
            slots = roster.loc[roster.partition.eq(split)]
            with_current = slots.loc[slots.profile_origin.eq(current_origin)]
            replacements = slots if replace_all else with_current
            if not np.array_equal(games.loc[games.partition.eq(split), "row"], np.arange(detail["count"])):
                raise ValueError(f"Game rows are out of order in {split}")
            with np.load(source / f"{split}.npz", allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            expected_ids = games.loc[games.partition.eq(split), "game_id"].to_numpy(dtype=str)
            np.testing.assert_array_equal(arrays["game_id"], expected_ids)
            for side in ("home", "away"):
                changes = replacements.loc[replacements.side.eq(side)]
                rows, indices = changes.row.to_numpy(), changes.slot.to_numpy()
                if not np.all(arrays[f"{side}_weights"][rows, indices] > 0):
                    raise ValueError(f"Profile replacement must target active slots in {split} {side}")
                np.testing.assert_array_equal(arrays[side][rows, indices, flag], changes.had_opening_profile)
                arrays[side][rows, indices] = normalized[changes.current_profile_row.to_numpy()]
            np.savez(staging / f"{split}.npz", **arrays)

            covered = slots.loc[slots.profile_origin.ne("imputed")]
            detail["profile_coverage"] = {
                "matched_slots": len(covered), "active_slots": len(slots),
                "slot_fraction": len(covered) / len(slots),
                "minute_share_fraction": float(covered.weight.sum() / slots.weight.sum()),
            }
            if replace_all:
                audit["partitions"][split] = {
                    "season_end_slots": len(with_current), "active_slots": len(slots),
                    "remaining_imputed_slots": len(slots) - len(covered),
                    "season_end_minute_fraction": float(with_current.minutes.sum() / slots.minutes.sum()),
                }
            else:
                audit["partitions"][split] = {
                    "filled_slots": len(with_current), "active_slots": len(slots),
                    "remaining_imputed_slots": len(slots) - len(covered),
                    "filled_minute_fraction": float(with_current.minutes.sum() / slots.minutes.sum()),
                }

        copyfile(source / "games.parquet", staging / "games.parquet")
        copyfile(source / "preprocessing.json", staging / "preprocessing.json")
        roster[[*roster_columns, "profile_origin"]].to_parquet(staging / "rosters.parquet", index=False)
        added = current_profiles.iloc[np.unique(current_rows[use_current])]
        profiles = added if replace_all else pd.concat([opening_profiles, added], ignore_index=True)
        profiles.drop_duplicates(PROFILE_KEYS).to_parquet(staging / "profiles.parquet", index=False)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared opening-only demo directory")
    parser.add_argument("output", type=Path, help="New directory for the same split with season-end profiles")
    parser.add_argument("--replace-all", action="store_true", help="Use season-end profiles for every active roster slot")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, replace_all=args.replace_all), indent=2))
