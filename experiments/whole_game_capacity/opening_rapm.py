"""Compare time-based player-ID regularized adjusted plus-minus on the matched opening folds.

Run from the repository root with PYTHONPATH=project_demo:. and the project virtualenv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from nba_lineup_demo.data.overlap import LINEUP_COLUMNS
from nba_lineup_demo.models.ridge import fit_probability_scale
from ..whole_game_training_seasons.ridge_overlap_report import score_predictions
from .opening_preseason_report import (
    ASOF_DATA, ASOF_FITS, ATTENTION_INPUTS, FOLDS, TARGET, paired_intervals, read_partition, score_forward_models,
)


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "project/data"
PLAYERS = LINEUP_COLUMNS["home"] + LINEUP_COLUMNS["away"]
# Penalties have the same units as the accumulated minutes in X'WX.
PENALTIES = (25, 100, 400, 1600, 6400, 25600)
HALF_LIVES = (None, 1095, 365)


def raw_stints():
    cols = ["game_id", "stint_id", "start_tenths", "end_tenths", "home_points", "away_points", *PLAYERS]
    return pd.concat([
        pd.read_parquet(RAW / folder / "stints/nba_5v5_stints.parquet", columns=cols)
        for folder in ("raw_9seasons", "raw_2026_27")
    ], ignore_index=True)


def design_for_fold(raw, data):
    games = pd.read_parquet(data / "games.parquet").sort_values("game_date", kind="stable").reset_index(drop=True)
    games["date"] = pd.to_datetime(games.game_date)
    ids = pd.Index(games.game_id)
    if not ids.is_unique:
        raise ValueError("Game IDs must be distinct within a fold")
    stints = raw.loc[raw.game_id.isin(ids)].sort_values(["game_id", "start_tenths"])
    game_row = ids.get_indexer(stints.game_id)
    totals = stints.groupby("game_id")[["home_points", "away_points"]].sum().reindex(ids)
    np.testing.assert_array_equal(totals.to_numpy(), games[totals.columns].to_numpy())
    starts, ends = stints[["start_tenths", "end_tenths"]].to_numpy().T
    first = np.r_[True, np.diff(game_row) != 0]
    if (np.any(starts[first] != 0) or np.any(ends <= starts)
            or not np.array_equal(starts[1:][~first[1:]], ends[:-1][~first[1:]])):
        raise ValueError("Observed rotations must cover each game continuously")
    minutes = (ends - starts) / 600
    margin = (stints.home_points - stints.away_points).to_numpy()
    players = stints[PLAYERS].to_numpy(dtype=np.int64)
    if np.any(players <= 0) or np.any(np.diff(np.sort(players, axis=1), axis=1) == 0):
        raise ValueError("A stint must contain ten distinct positive player IDs")
    train_rows = games.partition.to_numpy()[game_row] == "train"
    training_ids = pd.Index(np.unique(players[train_rows]))
    lineup = training_ids.get_indexer(players.ravel()).reshape(players.shape)
    game_design = np.zeros((len(ids), len(training_ids) + 1))
    for slot, sign in enumerate([1] * 5 + [-1] * 5):
        known = lineup[:, slot] >= 0
        np.add.at(game_design, (game_row[known], lineup[known, slot]), sign * minutes[known])
    game_design[:, -1] = np.bincount(game_row, weights=minutes, minlength=len(ids))
    # Verify the exact interval-derived player exposure against the prepared official rosters.
    roster = pd.read_parquet(data / "rosters.parquet", columns=["game_id", "side", "player_id", "minutes"])
    rid = training_ids.get_indexer(roster.player_id)
    known_roster = rid >= 0
    r_rows = ids.get_indexer(roster.game_id)
    signed_minutes = roster.minutes.to_numpy() * np.where(roster.side.eq("home"), 1., -1.)
    np.testing.assert_allclose(game_design[r_rows[known_roster], rid[known_roster]], signed_minutes[known_roster],
                               atol=.6 / 60 + 1e-7, rtol=0)
    if np.count_nonzero(game_design[:, :-1]) != known_roster.sum():
        raise ValueError("Player exposures do not match the archived active rosters")
    on_test = games.partition.to_numpy()[game_row] == "test"
    unknown = lineup[on_test] < 0
    missing_minutes = np.sum(unknown * minutes[on_test, None])
    coverage = (len(np.unique(players[on_test][unknown])), missing_minutes / (10 * minutes[on_test].sum()))
    return games, lineup, game_design, game_row, minutes, margin, coverage


def coefficients(lineup, minutes, margin, age_days, half_life, n_players):
    """Minimize sum of (recency * minutes * squared error in points/minute) plus L2."""
    decay = np.ones(len(minutes)) if half_life is None else np.exp2(-age_days / half_life)
    exposure = minutes * decay
    outcomes = margin * decay
    gram = np.zeros((n_players, n_players))
    rhs = np.zeros(n_players)
    weighted_lineup = np.zeros(n_players)
    # Accumulate only the ten signed, active indicators in each row of X.
    signs = [1] * 5 + [-1] * 5
    for j, left in enumerate(lineup.T):
        totals = np.bincount(left, weights=exposure, minlength=n_players)
        weighted_lineup += signs[j] * totals
        rhs += signs[j] * np.bincount(left, weights=outcomes, minlength=n_players)
        gram.flat[::n_players + 1] += totals
        for k in range(j):
            right = lineup[:, k]
            product = exposure * (signs[j] * signs[k])
            np.add.at(gram, (left, right), product)
            np.add.at(gram, (right, left), product)
    # Center the weighted design to exempt home advantage from shrinkage.
    total = exposure.sum()
    mean_x = weighted_lineup / total
    mean_y = outcomes.sum() / total
    gram -= np.outer(mean_x, weighted_lineup)
    rhs -= mean_y * weighted_lineup
    eigenvalues, basis = np.linalg.eigh(gram)
    projected = (basis.T @ rhs)[:, None]
    beta = basis @ (projected / (eigenvalues[:, None] + PENALTIES))
    return np.vstack([beta, mean_y - mean_x @ beta])


def fit_rapm(season, raw, data):
    games, lineup, game_design, stint_game, minutes, margin, coverage = design_for_fold(raw, data)
    train = games.partition.eq("train").to_numpy()
    val = games.partition.eq("validation").to_numpy()
    test = games.partition.eq("test").to_numpy()
    # The final quarter of training games supplies out-of-time margins for probability calibration.
    cutoff = games.loc[train, "date"].iloc[3 * train.sum() // 4]
    first = train & games.date.lt(cutoff).to_numpy()
    calibration = train & ~first
    if not games.date[train].max() < games.date[val].min() <= games.date[val].max() < games.date[test].min():
        raise ValueError("Chronological windows overlap")
    dates = games.date.to_numpy(dtype="datetime64[D]")
    actual = (games.home_points - games.away_points).to_numpy()
    best_loss = np.inf
    for half_life in HALF_LIVES:
        fits = []
        for fit_mask in (first, train):
            included = fit_mask[stint_game]
            age = (dates[fit_mask].max() - dates[stint_game[included]]).astype(int)
            fits.append(coefficients(lineup[included], minutes[included], margin[included], age,
                                     half_life, game_design.shape[1] - 1))
        calibration_margins = game_design[calibration] @ fits[0]
        validation_margins = game_design[val] @ fits[1]
        for j, penalty in enumerate(PENALTIES):
            scale = fit_probability_scale(calibration_margins[:, j], actual[calibration] > 0)
            logits = scale * validation_margins[:, j]
            loss = np.logaddexp(0, np.where(actual[val] > 0, -logits, logits)).mean()
            if loss < best_loss:
                best_loss = loss
                selected = (half_life, penalty, scale, fits[1][:, j].copy())
    half_life, penalty, scale, beta = selected
    # Match the original report's prediction order exactly before paired evaluation.
    ordered = games.index[test].to_numpy()[np.argsort(games.loc[test, "row"].to_numpy())]
    panel = read_partition(data, "test", ())
    np.testing.assert_array_equal(panel["game_id"], games.game_id.iloc[ordered].to_numpy())
    np.testing.assert_array_equal(panel["margin"], actual[ordered])
    predicted = np.asarray(game_design[ordered] @ beta)
    winner = actual[ordered] > 0
    probability = np.exp(-np.logaddexp(0., -scale * predicted))
    game_loss = np.logaddexp(0., np.where(winner, -scale * predicted, scale * predicted))
    _, metrics = score_predictions(game_design[val] @ beta, actual[val], predicted, actual[ordered])
    rapm = np.column_stack((metrics[:, 0], game_loss, metrics[:, 1], (winner - probability)**2))
    info = (train.sum(), val.sum(), len(ordered), np.count_nonzero(train[stint_game]), penalty,
            half_life, scale, coverage[0], coverage[1])
    out = pd.DataFrame({"game_id": panel["game_id"], "opening": season, "actual_margin": actual[ordered],
                        "rapm_margin": predicted, "rapm_home_probability": probability})
    return rapm, info, out


def evaluate(season, raw):
    data = ASOF_DATA / season / "data"
    rapm, info, out = fit_rapm(season, raw, data)
    panel = read_partition(data, "test", ATTENTION_INPUTS)
    results, margins = score_forward_models(data, ASOF_FITS / season, panel)
    models = {"RAPM": rapm}
    for key in ("ridge", "five"):
        correct, loss = results[key].T
        models[key] = np.column_stack((correct, loss, margins[key][:, 1], np.expm1(-loss)**2))
    out["hybrid_calibrated_absolute_margin_error"] = margins["five"][:, 2]
    return models, info, out


def report(models, details, predictions):
    names = {"RAPM": "Player-ID RAPM", "ridge": "Profile ridge", "five": "Ridge + co-play, five seeds"}
    earlier = list(models)[:3]
    rows = ["# Player-ID adjusted plus-minus against co-play on matched chronological openings", "",
            "Each stint contributes its home-minus-away point differential, ten signed player-ID indicators and an "
            "unpenalized home-court term. The response is points per minute, weighted by stint minutes. Game margins "
            "sum predicted stint rates times observed minutes. New players start at zero, the ridge prior mean. "
            "Every eligible training stint, including short and tied stints, is retained.", "",
            "Within each outer training fold, the earliest three quarters of games fit a model for each candidate. "
            "The remaining quarter, split on whole dates, supplies out-of-time margins to fit a positive win-logit "
            "slope. Candidate models then fit the entire outer training fold. The earlier checkpoint-validation "
            "period chooses the penalty (25, 100, 400, 1,600, 6,400 or 25,600 minute units) and data half-life "
            "(365 days, 1,095 days or no decay) by win log loss. The opening is scored once for that selection. "
            "The other predictors use the archived game-date checkpoint families and identical test game IDs.", "",
            "| Opening | Train | Validation | Opening games | Training stints | Penalty | Half-life days | "
            "Logit scale | New players | Their test-minute share |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for season, (train, val, n, stints, penalty, half_life, scale, unseen, share) in details.items():
        rows.append(f"| {season} | {train:,} | {val} | {n} | {stints:,} | {penalty:,} | "
                    f"{half_life or 'All dates equally'} | {scale:.4f} | {unseen} | {share:.2%} |")
    rows += ["", "Each cell gives winner accuracy, log loss, accuracy including the five-point near misses, "
             "and Brier score. Earlier openings receive equal weight. For the near-miss score the positive "
             "margin scale is fitted solely on earlier validation games.", "",
             "| Model | Earlier three | " + " | ".join(models) + " |",
             "|---|" + "---:|" * (len(models) + 1)]
    for key, name in names.items():
        means = {s: m[key].mean(axis=0) for s, m in models.items()}
        earlier_mean = np.mean([means[s] for s in earlier], axis=0)
        cells = [f"{acc:.2%} / {loss:.4f} / {near:.2%} / {br:.4f}" for acc, loss, near, br in
                 (earlier_mean, *means.values())]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    rows += ["", "Paired bootstrap differences below subtract RAPM from the five-seed hybrid. "
             "Each of the 4,000 draws resamples games within each opening with the fits held fixed.", "",
             "| Opening | Accuracy difference, pp | Log-loss difference | Near-miss difference, pp | Brier difference |",
             "|---|---:|---:|---:|---:|"]
    for label, seasons in (("Earlier three", earlier), (TARGET, [TARGET])):
        delta = [models[s]["five"] - models[s]["RAPM"] for s in seasons]
        cells = []
        for interval, factor in zip(paired_intervals(delta), (100, 1, 100, 1), strict=True):
            mean, low, high = np.array(interval) * factor
            digits = 2 if factor == 100 else 4
            cells.append(f"{mean:+.{digits}f} ({low:+.{digits}f}, {high:+.{digits}f})")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    rows += ["", "Game-margin errors below are in points. RAPM supplies its native margin, and the hybrid's "
             "logit is converted to points with the fold's earlier validation games. Historical values average the "
             "three per-opening MAEs and RMSEs equally.", "", "| Opening | RAPM MAE | Hybrid MAE | RAPM RMSE | Hybrid RMSE |",
             "|---|---:|---:|---:|---:|"]
    error_rows = {}
    for season, frame in predictions.groupby("opening", sort=False):
        rapm_error = (frame.rapm_margin - frame.actual_margin).abs()
        hybrid_error = frame.hybrid_calibrated_absolute_margin_error
        error_rows[season] = [rapm_error.mean(), hybrid_error.mean(), np.sqrt(np.mean(rapm_error**2)),
                              np.sqrt(np.mean(hybrid_error**2))]
    earlier_errors = np.mean([error_rows[s] for s in earlier], axis=0)
    for season, values in {"Earlier three": earlier_errors, **error_rows}.items():
        rows.append(f"| {season} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    rows += ["", "Reproduce from the repository root with the project virtual environment.", "",
             "```sh", "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_rapm",
             "```", ""]
    return "\n".join(rows)


def main():
    raw = raw_stints()
    models, details, predictions = {}, {}, []
    for season in (*FOLDS, TARGET):
        model, info, prediction = evaluate(season, raw)
        models[season], details[season] = model, info
        predictions.append(prediction)
        print(season, info, {k: a.mean(axis=0).round(4) for k, a in model.items()}, flush=True)
    output = HERE / "artifacts/opening_rapm"
    output.mkdir(exist_ok=True, parents=True)
    all_games = pd.concat(predictions, ignore_index=True)
    all_games.to_parquet(output / "predictions.parquet", index=False)
    (HERE / "OPENING_RAPM.md").write_text(report(models, details, all_games))


if __name__ == "__main__":
    main()
