"""Score the existing full-history fits on the opening of the following season."""

import json

import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import load_feature_plan, transform
from .opening_asof_data import current_test, fallback_vectors, fingerprint, history_for_fold, sources
from .opening_fold_data import SOURCE, selected_game_inputs
from .opening_preseason_report import score_forward_models
from .report_evaluation import ORIGINAL_RUNS
from .same_season import FULL_HISTORY_ROOT


SEASONS = {"2023-24": "2024-25", "2024-25": "2025-26", "2025-26": "2026-27"}
GAME_TARGET = 400
OUTPUT = FULL_HISTORY_ROOT.with_name("next_season_opening")


def historical_test(season, games, roster):
    regular = games.loc[games.season.eq(season) & games.season_type.eq("Regular Season")]
    cumulative = regular.groupby("game_date", sort=True).size().cumsum()
    end = cumulative.loc[cumulative.ge(GAME_TARGET)].index[0]
    opening = regular.loc[regular.game_date.le(end)]
    inputs = selected_game_inputs(opening.set_index("game_id", verify_integrity=True))
    opening = opening.assign(partition="test", row=np.arange(len(opening)))
    return opening, roster.loc[roster.game_id.isin(opening.game_id)].copy(), inputs


def opening_inputs(data, games, roster, panel, history, plan):
    manifest = json.loads((data / "manifest.json").read_text())
    scaler_path = data / "preprocessing.json"
    box, archive, seed_rates, hashes = history
    if (fingerprint(scaler_path) != manifest["preprocessing_sha256"]
            or hashes != manifest["asof"]["source_files_sha256"]):
        raise ValueError(f"Opening inputs must use the original profiles and training transform at {data}")
    state = json.loads(scaler_path.read_text())
    development = pd.read_parquet(data / "games.parquet", filters=[("partition", "in", ["train", "validation"])])
    if development.game_date.max() >= games.game_date.min() or set(development.game_id).intersection(games.game_id):
        raise ValueError("Opening test must follow all training and validation games")
    np.testing.assert_array_equal(panel["game_id"], games.game_id)
    np.testing.assert_array_equal(panel["margin"], games.home_points - games.away_points)
    np.testing.assert_array_equal(panel["home_win"], panel["margin"] > 0)

    entries = history_for_fold(box, pd.concat([development, games], ignore_index=True), roster, seed_rates)
    with_earlier_games = entries.history_last_date.notna()
    if not entries.loc[with_earlier_games, "history_last_date"].lt(entries.loc[with_earlier_games, "game_date"]).all():
        raise ValueError("Player history reaches into the game being scored")
    prior = entries.last_profile_season.eq(entries.profile_season)
    width, features = manifest["roster_width"], len(plan["feature_names"])
    descriptors = manifest["profile_feature_descriptors"]
    vectors = np.empty((len(entries), features), dtype=np.float32)
    vectors[prior] = transform(archive[entries.loc[prior, "archive_row"].to_numpy()], state)
    vectors[~prior] = fallback_vectors(entries.loc[~prior], archive, state, plan, descriptors)
    for side in ("home", "away"):
        use = entries.side.eq(side)
        row, slot = (entries.loc[use, column].to_numpy() for column in ("row", "slot"))
        weights = panel[f"{side}_weights"]
        np.testing.assert_array_equal(weights[row, slot], entries.loc[use, "weight"].to_numpy(dtype=np.float32))
        if use.sum() != np.count_nonzero(weights) or not np.isfinite(vectors[use]).all():
            raise ValueError(f"Incomplete {side} player inputs")
        panel[side] = np.zeros((len(games), width, features), dtype=np.float32)
        panel[side][row, slot] = vectors[use]
    return panel


def main():
    historical_games = pd.read_parquet(SOURCE / "games.parquet").sort_values(["game_date", "game_id"])
    historical_roster = pd.read_parquet(SOURCE / "rosters.parquet")
    descriptors = json.loads((SOURCE / "manifest.json").read_text())["profile_feature_descriptors"]
    plan = load_feature_plan()
    history = sources(descriptors, plan)
    summary, predictions = {}, []
    for season, next_season in SEASONS.items():
        data = FULL_HISTORY_ROOT / "asof" / season / "data"
        games, roster, original = (current_test(data) if next_season == "2026-27"
                                   else historical_test(next_season, historical_games, historical_roster))
        panel = opening_inputs(data, games, roster, original, history, plan)
        fits = FULL_HISTORY_ROOT / "fits" / season
        results, margins = score_forward_models(data, fits, panel, runs=ORIGINAL_RUNS, allow_extra_runs=True)
        test = games[["game_id", "game_date", "season"]].reset_index(drop=True)
        test = test.assign(actual_margin=panel["margin"], checkpoint_season=season)
        metrics = {}
        for key in ("ridge", "five"):
            correct, loss = results[key].T
            near = margins[key][:, 1]
            metrics[key] = {"correct": int(correct.sum()), "near_correct": int(near.sum()),
                            "accuracy": float(correct.mean()), "near": float(near.mean()), "loss": float(loss.mean())}
            test[f"{key}_home_probability"] = np.where(panel["home_win"], np.exp(-loss), -np.expm1(-loss))
            test[f"{key}_correct"] = correct.astype(bool)
            test[f"{key}_near"] = near.astype(bool)
            test[f"{key}_loss"] = loss
        summary[next_season] = {"checkpoint_season": season, "games": len(games), "first_date": games.game_date.min(),
                                "last_date": games.game_date.max(), "metrics": metrics}
        predictions.append(test)
        print(next_season, summary[next_season], flush=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    pd.concat(predictions, ignore_index=True).to_parquet(OUTPUT / "predictions.parquet", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
