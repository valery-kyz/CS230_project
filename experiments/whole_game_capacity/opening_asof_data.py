"""Build chronological opening folds with date-aware features for missing prior profiles."""

import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import clean_profile_rows, load_feature_plan, transform
from ..whole_game_teammate_pre_norm.forward import RAW as CURRENT, build_panel, load_panel
from .chronological_data import RAW
from .midseason_data import DATA as LATEST_STRICT
from .opening_fold_data import FOLDS as HISTORICAL, ROOT as STRICT_ROOT, write_json


FOLDS = (*HISTORICAL, "2026-27")
ROOT = STRICT_ROOT.with_name("opening_asof")
PARTITIONS = ("train", "validation", "test")
RATE_FIELDS = ("base_pg_GP", "base_pg_MIN", "base_pg_PTS")
SEED_SEASON = "2016-17"
PRIOR_GAMES = 5.
PRIOR_MINUTES = 100.
POLICY = {
    "profile_timing": "asof-missing", "version": 1, "prior_games": PRIOR_GAMES, "prior_minutes": PRIOR_MINUTES,
    "prior_snapshot": "Latest available strictly earlier NBA regular-season profile",
    "population_prior": "Pooled positive-minute training appearances by players with no earlier full-season profile, "
                        "using training dates strictly before each game, seeded on the first day by 2016-17 league rates",
    "box_history": "Recorded current-season regular-season and playoff appearances on earlier calendar dates across teams",
    "updated_fields_when_previous_season_missing": list(RATE_FIELDS),
    "flags": "has_season_profile marks an immediately previous-season profile; missing fraction counts available "
             "source fields, including three observed box-score fields once there is personal history",
    "preprocessing": "Original strict fold's fitted train-only imputation, clipping and scaling (GP clips to 1–82)",
}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def sources(descriptors, plan):
    profile_files = [base / "profiles/profiles.parquet" for base in (RAW, CURRENT)]
    box_files = [base / "boxscores/player_game_stats.parquet" for base in (RAW, CURRENT)]
    raw = pd.concat([pd.read_parquet(path, filters=[("season_type", "==", "Regular Season")])
                     for path in profile_files], ignore_index=True).sort_values(["season", "player_id"]).reset_index(drop=True)
    index = raw[["season", "player_id"]].copy()
    index["archive_row"] = index.index
    index.set_index(["season", "player_id"], verify_integrity=True)
    clean = clean_profile_rows(raw, plan, descriptors)

    # Used only before a training newcomer has accumulated any recorded playing time.
    seed = raw.loc[raw.season.eq(SEED_SEASON), list(RATE_FIELDS)].dropna()
    played = seed.base_pg_GP.sum()
    minutes = (seed.base_pg_MIN * seed.base_pg_GP).sum()
    points = (seed.base_pg_PTS * seed.base_pg_GP).sum()
    seed_rates = (minutes / played, points / minutes)
    cols = ["season", "season_type", "game_id", "game_date", "player_id", "minutes", "pts"]
    box = pd.concat([pd.read_parquet(path, columns=cols) for path in box_files], ignore_index=True)
    box = box.loc[box.minutes.gt(0)].copy()
    box["game_date"] = pd.to_datetime(box.game_date).dt.strftime("%Y-%m-%d")
    box.set_index(["game_id", "player_id"], verify_integrity=True)
    if (not box.season_type.isin(["Regular Season", "Playoffs"]).all() or
            box[["pts", "minutes", "game_date"]].isna().any().any()):
        raise ValueError("Incomplete positive-minute box scores")
    box["minutes"] = box.minutes.astype(float)
    box["pts"] = box.pts.astype(float)
    # Each season uses only regular-season snapshots completed before its start.
    past = []
    for season in sorted(box.season.unique()):
        last = index.loc[index.season < season].drop_duplicates("player_id", keep="last").copy()
        last = last.rename(columns={"season": "last_profile_season"}).assign(season=season)
        past.append(last)
    box = box.merge(pd.concat(past), on=["season", "player_id"], how="left", validate="many_to_one")
    box["archive_row"] = box.archive_row.fillna(-1).astype(int)
    day_keys = ["season", "player_id", "game_date"]
    daily = box.groupby(day_keys, as_index=False, sort=True).agg(games=("game_id", "size"),
                                                                 minutes=("minutes", "sum"), points=("pts", "sum"))
    by_player = daily.groupby(["season", "player_id"], sort=False)
    for field in ("games", "minutes", "points"):
        daily["previous_" + field] = by_player[field].cumsum() - daily[field]
    daily["history_last_date"] = by_player.game_date.shift()
    assert (daily.loc[daily.previous_games.gt(0), "history_last_date"] <
            daily.loc[daily.previous_games.gt(0), "game_date"]).all()
    box = box.merge(daily[day_keys + ["previous_games", "previous_minutes", "previous_points", "history_last_date"]],
                    on=day_keys, validate="many_to_one")
    hashes = {str(path.relative_to(RAW.parents[2])) if path.is_absolute() else str(path): fingerprint(path)
              for path in [*profile_files, *box_files]}
    return box, clean, seed_rates, hashes


def current_test(source):
    panel, prior_profiles = load_panel()
    arrays, _ = build_panel(source, panel, prior_profiles)
    games, rosters = [], []
    for row, (game, home, away, _) in enumerate(panel):
        games.append({**game, "partition": "test", "row": row})
        for side, team in (("home", home), ("away", away)):
            for slot, player in enumerate(team.itertuples()):
                rosters.append(dict(game_id=game["game_id"], side=side, slot=slot, player_id=player.player_id,
                                    minutes=player.minutes, weight=arrays[side + "_weights"][row, slot],
                                    profile_season="2025-26", profile_season_type="Regular Season"))
    return pd.DataFrame(games), pd.DataFrame(rosters), arrays


def history_for_fold(box, games, roster, seed_rates):
    # Only eligible training games contribute to the population estimate. Personal history uses all recorded boxes.
    train_games = games.loc[games.partition.eq("train"), "game_id"]
    beginners = box.loc[box.archive_row.eq(-1) & box.game_id.isin(train_games)]
    counts = beginners.groupby("game_date").agg(games=("minutes", "size"), minutes=("minutes", "sum"), pts=("pts", "sum"))
    dates = pd.Index(sorted(games.game_date.unique()), name="game_date")
    preceding = counts.reindex(dates, fill_value=0).cumsum().shift(fill_value=0)
    weighted = pd.DataFrame({"population_mpg": preceding.minutes.div(preceding.games).fillna(seed_rates[0]),
                             "population_ppm": preceding.pts.div(preceding.minutes).fillna(seed_rates[1])})
    joined = roster.merge(games[["game_id", "season", "season_type", "game_date", "partition", "row"]],
                          on="game_id", validate="many_to_one")
    lookup = ["game_id", "player_id", "season", "season_type", "game_date"]
    joined = joined.merge(box[[*lookup, "minutes", "last_profile_season", "archive_row", "previous_games",
                               "previous_minutes", "previous_points", "history_last_date"]],
                          on=lookup, validate="one_to_one", how="left", suffixes=("", "_box"))
    np.testing.assert_allclose(joined.minutes, joined.minutes_box, rtol=0, atol=1e-5)
    return joined.join(weighted, on="game_date", validate="many_to_one")


def fallback_vectors(rows, archive, state, plan, descriptors):
    names = plan["feature_names"]
    gp, mpg, ppg = [names.index(f) for f in RATE_FIELDS]
    fraction = names.index("season_stats_missing_fraction")
    flag = names.index("has_season_profile")
    empty = clean_profile_rows([None], plan, descriptors)[0]
    raw = np.repeat(empty[None, :], len(rows), axis=0)
    older = rows.archive_row.ge(0).to_numpy()
    raw[older] = archive[rows.loc[older, "archive_row"].to_numpy()]
    prior_mpg = rows.population_mpg.to_numpy().copy()
    prior_ppm = rows.population_ppm.to_numpy().copy()
    # A missing or invalid older per-game rate falls back to the training newcomer population.
    known_minutes = older & np.isfinite(raw[:, mpg]) & (raw[:, mpg] > 0)
    known_points = known_minutes & np.isfinite(raw[:, ppg])
    prior_mpg[known_minutes] = raw[known_minutes, mpg]
    prior_ppm[known_points] = raw[known_points, ppg] / raw[known_points, mpg]
    games = rows.previous_games.to_numpy()
    minutes = rows.previous_minutes.to_numpy()
    points = rows.previous_points.to_numpy()
    estimated_mpg = (PRIOR_GAMES * prior_mpg + minutes) / (PRIOR_GAMES + games)
    estimated_ppm = (PRIOR_MINUTES * prior_ppm + points) / (PRIOR_MINUTES + minutes)
    observed_fields_added = np.isnan(raw[:, [gp, mpg, ppg]]).sum(axis=1) * (games > 0)
    raw[:, fraction] = np.clip(raw[:, fraction] - observed_fields_added / plan["missing_fraction_denominator"], 0, 1)
    raw[:, flag] = 0
    raw[:, gp], raw[:, mpg], raw[:, ppg] = games, estimated_mpg, estimated_mpg * estimated_ppm
    return transform(raw, state)


def prepare(season, history, plan, *, strict_root=STRICT_ROOT, output_root=ROOT):
    fold = output_root / season
    fold.mkdir(parents=True, exist_ok=True)
    strict = (LATEST_STRICT if season == "2026-27" else strict_root / season / "data")
    manifest = json.loads((strict / "manifest.json").read_text())
    state = json.loads((strict / "preprocessing.json").read_text())
    box, archive, seed_rates, hashes = history
    recipe = {**POLICY, "season": season, "source_files_sha256": hashes,
              "strict_manifest_sha256": fingerprint(strict / "manifest.json"),
              "strict_preprocessing_sha256": fingerprint(strict / "preprocessing.json")}
    with (fold / ".prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        target = fold / "data"
        if target.exists():
            if json.loads((target / "manifest.json").read_text())["asof"] != recipe:
                raise ValueError(f"Existing {season} artifact has different settings")
            return
        games = pd.read_parquet(strict / "games.parquet")
        roster = pd.read_parquet(strict / "rosters.parquet")
        forward = None
        if season == "2026-27":
            games = games[games.partition.isin(["train", "validation"])]
            roster = roster[roster.game_id.isin(games.game_id)]
            test_games, test_roster, forward = current_test(strict)
            games = pd.concat([games, test_games], ignore_index=True)
            roster = pd.concat([roster, test_roster], ignore_index=True)
        games.set_index("game_id", verify_integrity=True)
        entries = history_for_fold(box, games, roster, seed_rates)
        entries["source"] = np.select([entries.last_profile_season.eq(entries.profile_season), entries.archive_row.ge(0)],
                                      ["prior", "older"], default="newcomer")
        missing = entries.source.ne("prior")
        flag = plan["feature_names"].index("has_season_profile")
        summaries = {}
        with TemporaryDirectory(prefix=".prepare-", dir=fold) as tmp:
            work = Path(tmp) / "data"
            work.mkdir()
            for part in PARTITIONS:
                part_games = games.loc[games.partition.eq(part)].sort_values("row")
                if part == "test" and forward is not None:
                    arrays = forward
                else:
                    with np.load(strict / f"{part}.npz", allow_pickle=False) as original:
                        arrays = {key: original[key] for key in original.files}
                np.testing.assert_array_equal(arrays["game_id"], part_games.game_id)
                np.testing.assert_array_equal(arrays["margin"], part_games.home_points - part_games.away_points)
                np.testing.assert_array_equal(arrays["home_win"], arrays["margin"] > 0)
                for side in ("home", "away"):
                    side_rows = entries.loc[entries.partition.eq(part) & entries.side.eq(side)]
                    row, slot = side_rows.row.to_numpy(), side_rows.slot.to_numpy()
                    side_missing = missing.loc[side_rows.index].to_numpy()
                    weights = arrays[side + "_weights"]
                    if len(side_rows) != np.count_nonzero(weights):
                        raise ValueError(f"Roster/active slots differ in {part} {side}")
                    np.testing.assert_array_equal(weights[row, slot], side_rows.weight.to_numpy(dtype=np.float32))
                    np.testing.assert_array_equal(arrays[side][row, slot, flag], ~side_missing)
                    source_rows = side_rows.loc[side_missing]
                    arrays[side][row[side_missing], slot[side_missing]] = fallback_vectors(
                        source_rows, archive, state, plan, manifest["profile_feature_descriptors"])
                np.savez(work / f"{part}.npz", **arrays)
                group = entries.loc[entries.partition.eq(part)]
                by_source = {}
                for src, rows in group.groupby("source"):
                    by_source[src] = {"appearances": len(rows), "minutes": float(rows.minutes.sum()),
                                      "with_recorded_prior_days": int(rows.previous_games.gt(0).sum())}
                summaries[part] = {"count": len(part_games), "first_date": part_games.game_date.min(),
                                   "last_date": part_games.game_date.max(), "sources": by_source,
                                   "ordered_ids_sha256": sha256("\n".join(arrays["game_id"]).encode()).hexdigest()}
                del arrays
            games.to_parquet(work / "games.parquet", index=False)
            # Persist the provenance of each player's inputs without storing the outcome of that day's box score.
            entries.drop(columns=["minutes_box", "archive_row"]).to_parquet(work / "rosters.parquet", index=False)
            (work / "preprocessing.json").write_bytes((strict / "preprocessing.json").read_bytes())
            output_manifest = {k: manifest[k] for k in ("feature_names", "roster_width", "profile_feature_descriptors")}
            output_manifest.update(profile_timing=POLICY["profile_timing"], split_strategy="chronological", asof=recipe,
                                   partitions=summaries, preprocessing_sha256=recipe["strict_preprocessing_sha256"])
            write_json(work / "manifest.json", output_manifest)
            write_json(Path(tmp) / "protocol.json", {"asof": recipe, "partitions": summaries})
            (Path(tmp) / "protocol.json").replace(fold / "protocol.json")
            work.rename(target)
    print(f"Ready {season}: {summaries['test']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", nargs="+", choices=FOLDS, default=FOLDS)
    args = parser.parse_args()
    feature_plan = load_feature_plan()
    source_manifest = json.loads((LATEST_STRICT / "manifest.json").read_text())
    source_history = sources(source_manifest["profile_feature_descriptors"], feature_plan)
    for fold_season in args.season:
        prepare(fold_season, source_history, feature_plan)
