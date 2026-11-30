"""Score the saved models with preseason profiles and date-aware fallback on 2026–27 games."""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import load_feature_plan
from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.models.ridge import CORE_INPUTS
from ..whole_game_attention_comparison import archived_predictions, read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_training_seasons.pooling_report import MARGIN_TOLERANCE
from ..whole_game_training_seasons.ridge_overlap_report import score_predictions
from .midseason_data import DATA as LATEST_STRICT
from .opening_asof_data import fallback_vectors, fingerprint, history_for_fold, sources
from .opening_asof_report import cell
from .opening_fold_data import FOLDS, GAME_INPUTS
from .opening_original_ensemble_report import FIVE_RUNS, RUNS as TWO_RUNS, compare
from .opening_season_end_report import ARMS, ASOF_DATA, ASOF_FITS, EXTRAS, HEADLINES, SINGLES, check_matched_runs
from .opening_tanh_report import paired_intervals


TARGET = "2026-27"
REPORT = Path(__file__).with_name("OPENING_PRESEASON_2026_27.md")
RUNS = {**{seed: f"{run}/original" for seed, run in FIVE_RUNS.items()},
        **{run: run for run in EXTRAS}}
MODELS = {**HEADLINES, **SINGLES, **EXTRAS}
ASOF, FINAL = ARMS


def opening_histories(games, plan):
    """Rebuild the established fallback history using each training fold's population prior."""
    archive = ASOF_DATA / TARGET / "data"
    manifest = json.loads((archive / "manifest.json").read_text())
    box, profiles, seed_rates, hashes = sources(manifest["profile_feature_descriptors"], plan)
    if hashes != manifest["asof"]["source_files_sha256"]:
        raise ValueError("The date-aware sources differ from the archived opening")
    game_columns = ["game_id", "season", "season_type", "game_date", "partition", "row"]
    opening = pd.read_parquet(archive / "games.parquet", columns=game_columns,
                              filters=[("partition", "==", "test")]).sort_values("row")
    np.testing.assert_array_equal(opening.game_id, [game[0]["game_id"] for game in games])
    np.testing.assert_array_equal(opening.game_date, [game[0]["game_date"] for game in games])
    roster_columns = ["game_id", "side", "slot", "player_id", "minutes", "profile_season"]
    roster = pd.read_parquet(archive / "rosters.parquet", columns=roster_columns,
                             filters=[("partition", "==", "test")])
    for side, index in (("home", 1), ("away", 2)):
        ordered = roster.loc[roster.side.eq(side)].merge(opening[["game_id", "row"]], on="game_id",
                                                          validate="many_to_one").sort_values(["row", "slot"])
        np.testing.assert_array_equal(ordered.player_id, np.concatenate([game[index].player_id for game in games]))
        np.testing.assert_allclose(ordered.minutes, np.concatenate([game[index].minutes for game in games]),
                                   rtol=0, atol=1e-5)
    missing = {}
    for season in (*FOLDS, TARGET):
        training = pd.read_parquet(ASOF_DATA / season / "data/games.parquet", columns=game_columns,
                                   filters=[("partition", "==", "train")])
        if training.game_date.max() >= opening.game_date.min():
            raise ValueError(f"The training games must precede the opening for {season}")
        rows = history_for_fold(box, pd.concat([training, opening], ignore_index=True), roster, seed_rates)
        selected = rows.loc[~rows.last_profile_season.eq(rows.profile_season)]
        personal = selected.loc[selected.previous_games.gt(0)]
        if (selected[["previous_games", "population_mpg", "population_ppm"]].isna().any().any()
                or not personal.history_last_date.lt(personal.game_date).all()):
            raise ValueError(f"Invalid fallback history for {season}")
        missing[season] = selected
    return missing, profiles


def ensemble_logit(member_scores, members):
    """Return the logit of the ensemble's equal-weight home-win probability."""
    logits = np.stack([member_scores[seed] for seed in members])
    log_home = -np.logaddexp(0., -logits)
    log_away = -np.logaddexp(0., logits)
    return np.logaddexp.reduce(log_home, axis=0) - np.logaddexp.reduce(log_away, axis=0)


def preseason_panel(season, data, games, profiles, reference, missing, profile_bank, plan):
    manifest = json.loads((data / "manifest.json").read_text())
    scaler_hash = fingerprint(data / "preprocessing.json")
    if scaler_hash != manifest["preprocessing_sha256"]:
        raise ValueError(f"Unexpected preprocessing at {data}")
    source = data
    if season == TARGET:
        # The date-aware archive already contains the holdout. Use its historical
        # source to build the strict panel with the same frozen transform.
        source = LATEST_STRICT
        strict_manifest = json.loads((source / "manifest.json").read_text())
        if fingerprint(source / "preprocessing.json") != scaler_hash or any(
            strict_manifest[key] != manifest[key]
            for key in ("feature_names", "roster_width", "profile_feature_descriptors")
        ):
            raise ValueError("The strict archive uses a different feature transform")
    panel, coverage = build_panel(source, games, profiles)
    for name in GAME_INPUTS:
        np.testing.assert_array_equal(panel[name], reference[name], err_msg=name)
    state = json.loads((data / "preprocessing.json").read_text())
    flag = manifest["feature_names"].index("has_season_profile")
    for side in ("home", "away"):
        active = panel[f"{side}_weights"] > 0
        present = panel[side][:, :, flag] == 1
        rows = missing.loc[missing.side.eq(side)]
        game_indices, slots = rows.row.to_numpy(), rows.slot.to_numpy()
        np.testing.assert_array_equal(panel["game_id"][game_indices], rows.game_id)
        replace = np.zeros_like(active)
        replace[game_indices, slots] = True
        np.testing.assert_array_equal(replace, active & ~present)
        panel[side][game_indices, slots] = fallback_vectors(
            rows, profile_bank, state, plan, manifest["profile_feature_descriptors"])
        if season == TARGET:
            np.testing.assert_array_equal(panel[side], reference[side], err_msg=f"Date-aware {side} profiles")
    return panel, coverage


def score_forward_models(data, fit_dir, panel, *, runs=RUNS, allow_extra_runs=False):
    """Score the saved forward-ridge models and apply their validation margin scales."""
    data_hash = fingerprint(data / "manifest.json")
    ridge_dir = fit_dir / "ridge"
    ridge_path = ridge_dir / "model.keras"
    ridge_hash = fingerprint(ridge_path)
    offset_hash = fingerprint(ridge_dir / "offsets.parquet")
    ridge_config = json.loads((ridge_dir / "result.json").read_text())
    if ridge_config["data_manifest_sha256"] != data_hash:
        raise ValueError(f"Unexpected ridge input data at {ridge_dir}")
    ridge = keras.saving.load_model(ridge_path, compile=False)
    validation = read_partition(data, "validation", CORE_INPUTS)
    if np.intersect1d(validation["game_id"], panel["game_id"]).size:
        raise ValueError(f"Margin calibration overlaps the evaluation games at {data}")
    ridge_test = score(ridge, panel, CORE_INPUTS)
    ridge_validation = score(ridge, validation, CORE_INPUTS)
    margin_validation = {"ridge": ridge_validation["margin"]}
    margin_test = {"ridge": ridge_test["margin"]}
    archived = {str(path.parent.relative_to(fit_dir)) for path in fit_dir.glob("forward*/*/result.json")}
    expected = set(runs.values())
    if not expected.issubset(archived) or (not allow_extra_runs and archived != expected):
        raise ValueError(f"Unexpected checkpoint inventory at {fit_dir}")
    members, variants = {}, {}
    truth = panel["home_win"]
    for key, run in runs.items():
        path = fit_dir / run
        metadata = json.loads((path / "result.json").read_text())
        protocol = metadata["protocol"]
        seed = key if isinstance(key, int) else 42
        if (metadata["training_seed"] != seed or metadata["model"] != path.name
                or metadata["data_manifest_sha256"] != data_hash
                or protocol["ridge_offsets"] != "forward"
                or protocol["forward_model_sha256"] != ridge_hash
                or protocol["forward_offsets_sha256"] != offset_hash):
            raise ValueError(f"Unexpected saved fit settings at {path}")
        model = keras.saving.load_model(path / "model.keras", compile=False)
        raw = score(model, panel, ATTENTION_INPUTS)
        np.testing.assert_allclose(raw["base_logit"], ridge_test["logit"], rtol=0, atol=1e-9)
        saved = archived_predictions(path.parent, path.name, "validation", validation)
        np.testing.assert_array_equal(saved.actual_margin, validation["margin"])
        np.testing.assert_allclose(saved.base_logit, ridge_validation["logit"], rtol=0, atol=1e-9)
        margin_validation[key] = saved.total_logit.to_numpy()
        margin_test[key] = raw["total_logit"]
        if isinstance(key, int):
            members[key] = raw
        else:
            logits, _, picks = outcome(raw)
            variants[key] = np.column_stack((picks == truth, np.logaddexp(0, np.where(truth, -logits, logits))))
    results, _ = compare(members, truth)
    results.update(variants)
    if not all(np.isfinite(rows).all() for rows in results.values()):
        raise ValueError(f"Nonfinite predictions for {fit_dir}")
    for key, seeds in (("ensemble", TWO_RUNS), ("five", FIVE_RUNS)):
        margin_validation[key] = ensemble_logit(margin_validation, seeds)
        margin_test[key] = ensemble_logit(margin_test, seeds)
    margins = {}
    for key in results:
        _, values = score_predictions(margin_validation[key], validation["margin"],
                                      margin_test[key], panel["margin"])
        np.testing.assert_array_equal(values[:, 0], results[key][:, 0])
        margins[key] = values
    return results, margins


def evaluate(season, data_root, fit_root, games, profiles, reference, missing, profile_bank, plan):
    data = data_root / season / "data"
    panel, coverage = preseason_panel(season, data, games, profiles, reference, missing, profile_bank, plan)
    results, margins = score_forward_models(data, fit_root / season, panel)
    manifest = json.loads((data / "manifest.json").read_text())
    return results, manifest["partitions"], coverage, margins


def near_miss_cell(values):
    winners, credited = values[:, 0], values[:, 1]
    return f"{int(credited.sum())}/{len(values)} ({credited.mean():.2%}, +{int(credited.sum() - winners.sum())})"


def table(columns, format_cell=cell):
    lines = ["| Model | " + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for key, name in MODELS.items():
        lines.append(f"| {name} | " + " | ".join(format_cell(results[key]) for results in columns.values()) + " |")
    return lines


def report(groups, coverage, games, missing):
    season = FOLDS[-1]
    n = len(games)
    start, end = games[0][0]["game_date"], games[-1][0]["game_date"]
    matched = groups[season, ASOF][1]
    newer = groups[TARGET, ASOF][1]
    lines = [
        "# 2026–27 opening results with preseason profiles and date-aware fallback", "",
        f"The evaluation covers {n} regular-season games from {start} through {end}. The completed 2025–26 "
        f"regular-season profiles cover {coverage:.2%} of minutes. For the remaining {len(missing):,} "
        "player-game appearances, the fallback starts from the latest available older profile or a training-fold "
        "newcomer average. It updates games played, minutes per game, and points per game using the player's box "
        f"scores from strictly earlier dates that season. {missing.archive_row.ge(0).sum():,} fallback "
        f"appearances had an older profile and {missing.previous_games.gt(0).sum():,} had earlier current-season "
        "games. Each training fold supplies its own population prior and each model uses its saved preprocessing. "
        "Rosters, minutes and court overlap come from the completed games.", "",
        "Each table entry gives correct picks, accuracy and binary log loss. Each ensemble averages its original "
        "members’ home-win probabilities equally. All three saved season-end training folds and their matched "
        "game-date counterparts were evaluated, along with the newer game-date checkpoints.", "",
        "## Most recent matched training splits", "",
        f"The first two columns share {matched['train']['count']:,} training games through "
        f"{matched['train']['last_date']} and a validation window ending {matched['validation']['last_date']}. "
        f"The third column adds training games through {newer['train']['last_date']} for "
        f"{newer['train']['count']:,} training games, with validation through {newer['validation']['last_date']}.", "",
    ]
    lines += table({"Game-date training profiles": groups[season, ASOF][0],
                    "Season-end training profiles": groups[season, FINAL][0],
                    "Newer game-date fit": groups[TARGET, ASOF][0]})
    lines += ["", "## Paired differences on the same 286 games", "",
              "The first five rows compare training-profile timing with the training games held "
              "fixed. Intervals resample paired games and hold the trained models fixed.", "",
              "| Comparison | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |",
              "| --- | ---: | ---: |"]
    before, after = groups[season, ASOF][0], groups[season, FINAL][0]
    differences = {f"Season end minus game date, {HEADLINES[key]}": after[key] - before[key]
                   for key in HEADLINES}
    differences["Season end minus game date, two-layer query + tanh"] = after["forward/tanh_q"] - before["forward/tanh_q"]
    differences["Five seeds minus ridge, season-end training"] = after["five"] - after["ridge"]
    for label, delta in differences.items():
        (acc, acc_low, acc_high), (loss, loss_low, loss_high) = paired_intervals([delta])
        lines.append(f"| {label} | {acc*100:+.2f} ({acc_low*100:+.2f}, {acc_high*100:+.2f}) | "
                     f"{loss:+.4f} ({loss_low:+.4f}, {loss_high:+.4f}) |")
    lines += ["", "## Accuracy with five-point near misses", "",
              "Every correct winner counts. A wrong pick earns credit when the predicted home-minus-away "
              f"margin is within {MARGIN_TOLERANCE} points of the final margin. Each model's positive margin "
              "multiplier is fitted on its earlier validation games. Ridge uses its margin prediction as the "
              "input to that calibration. Attention uses the win logit. An ensemble uses the logit of its "
              "average win probability. Each cell shows credited games, percentage, and additional games "
              "credited for near misses.", ""]
    lines += table({"Game-date training profiles": groups[season, ASOF][3],
                    "Season-end training profiles": groups[season, FINAL][3],
                    "Newer game-date fit": groups[TARGET, ASOF][3]}, near_miss_cell)
    for older in FOLDS[:-1]:
        splits = groups[older, ASOF][1]
        lines += ["", f"## Earlier training fold for the {older} opening", "",
                  f"Training ended {splits['train']['last_date']} and validation ended "
                  f"{splits['validation']['last_date']}. All scores below use the same 2026–27 games.", ""]
        lines += table({label: groups[older, label][0] for label in ARMS})
        lines += ["", "### Accuracy with five-point near misses", ""]
        lines += table({label: groups[older, label][3] for label in ARMS}, near_miss_cell)
    lines += ["", "## Reproduction", "",
              "Use the [saved chronological fits](OPENING_SEASON_END.md#reproduction) and run from the repository root.", "",
              "```sh", "export PYTHONPATH=project_demo:.",
              "export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_preseason_report",
              "```"]
    return "\n".join(lines) + "\n"


def main():
    games, profiles = load_panel()
    plan = load_feature_plan()
    missing, bank = opening_histories(games, plan)
    reference = read_partition(ASOF_DATA / TARGET / "data", "test", ATTENTION_INPUTS)
    groups = {}
    for season in reversed(FOLDS):
        check_matched_runs(season)
        for label, (data, fits) in ARMS.items():
            groups[season, label] = evaluate(season, data, fits, games, profiles, reference,
                                              missing[season], bank, plan)
            print(f"Verified {season}, {label}", flush=True)
    groups[TARGET, ASOF] = evaluate(TARGET, ASOF_DATA, ASOF_FITS, games, profiles, reference,
                                     missing[TARGET], bank, plan)
    print(f"Verified {TARGET}, {ASOF}", flush=True)
    coverage = [group[2] for group in groups.values()]
    np.testing.assert_array_equal(coverage, np.repeat(coverage[0], len(coverage)))
    REPORT.write_text(report(groups, coverage[0], games, missing[TARGET]))
    print(REPORT)


if __name__ == "__main__":
    main()
