"""Compare saved capacity variants on paired validation games and probe the finalists."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_ARTIFACTS = HERE / "artifacts"
DEFAULT_STINTS = ROOT / "project/data/raw_9seasons/stints/nba_5v5_stints.parquet"


@dataclass
class Fit:
    directory: Path
    ids: pd.Index
    wins: np.ndarray
    logits: np.ndarray
    epoch: int
    loss: np.ndarray
    correct: np.ndarray
    metadata: dict
    base_logits: np.ndarray


def game_metrics(logits, wins):
    """Return per-game binary log loss and correctness, with ties awarded to away."""
    return np.logaddexp(0.0, np.where(wins, -logits, logits)), ((logits > 0) == wins).astype(float)


def read_fit(directory):
    prediction = pd.read_parquet(directory / "predictions-validation.parquet").set_index("game_id").sort_index()
    if prediction.empty or not prediction.index.is_unique or prediction.index.hasnans:
        raise ValueError(f"Expected distinct validation game IDs in {directory}")
    if not prediction.home_win.isin([0, 1]).all():
        raise ValueError(f"Missing or invalid outcomes in {directory}")
    logits = prediction.total_logit.to_numpy(dtype=float)
    wins = prediction.home_win.to_numpy(dtype=bool)
    if not np.isfinite(logits).all():
        raise ValueError(f"Nonfinite logits in {directory}")
    np.testing.assert_allclose(np.exp(-np.logaddexp(0, -logits)), prediction.home_win_probability,
                               atol=1e-6, rtol=1e-6)
    epoch = json.loads((directory / "history.json").read_text())["selected_epoch"]
    meta = json.loads((directory / "result.json").read_text())
    loss, correct = game_metrics(logits, wins)
    if meta["selected_epoch"] != epoch:
        raise ValueError(f"Checkpoint selection differs between history and result at {directory}")
    np.testing.assert_allclose([loss.mean(), correct.mean()],
                               [meta["validation_log_loss"], meta["validation_accuracy"]], atol=1e-8, rtol=0)
    base = prediction.base_logit.to_numpy(dtype=float)
    if not np.isfinite(base).all():
        raise ValueError(f"Nonfinite frozen ridge logits in {directory}")
    return Fit(directory, prediction.index, wins, logits, int(epoch), loss, correct, meta, base)


class PairedGames:
    """Draw games once per bootstrap replicate and preserve repeated IDs across fits."""

    def __init__(self, fits, repeats, seed):
        universe = pd.Index(sorted(set().union(*(fit.ids for fit in fits.values()))))
        positions = {key: universe.get_indexer(fit.ids) for key, fit in fits.items()}
        self.weights = {key: np.empty((repeats, len(idx)), np.float32) for key, idx in positions.items()}
        rng = np.random.default_rng(seed)
        n = len(universe)
        for start in range(0, repeats, 64):
            size = min(64, repeats - start)
            draws = rng.integers(n, size=(size, n)) + np.arange(size)[:, None] * n
            counts = np.bincount(draws.ravel(), minlength=size * n).reshape(size, n)
            for key, idx in positions.items():
                weights = counts[:, idx]
                sampled = weights.sum(axis=1, keepdims=True)
                if np.any(sampled == 0):
                    raise ValueError("No sampled validation game in a split. Increase the split size.")
                self.weights[key][start:start + size] = weights / sampled

    def estimate(self, values):
        # Each fit has equal weight even if validation set sizes differ.
        average = np.mean([v.mean() for v in values.values()])
        replicates = np.mean([self.weights[key] @ value.astype(np.float32) for key, value in values.items()], axis=0)
        lower, upper = np.quantile(replicates, [0.025, 0.975])
        return {"mean": float(average), "lower": float(lower), "upper": float(upper)}


def compare(artifacts, seeds, draws, bootstrap_seed):
    fits, rows = {}, {}
    for folder in sorted(artifacts.glob("variant_*")):
        variant = folder.name.removeprefix("variant_")
        completed = {seed: read_fit(folder / f"seed_{seed}") for seed in seeds
                     if (folder / f"seed_{seed}/predictions-validation.parquet").is_file()}
        if not completed:
            continue
        fits[variant] = completed
        rows[variant] = {"fits": {seed: {
            "games": len(fit.ids), "selected_epoch": fit.epoch,
            "log_loss": float(fit.loss.mean()), "accuracy": float(fit.correct.mean()),
        } for seed, fit in completed.items()}}
    if set(fits.get("0", {})) != set(seeds):
        raise ValueError(f"Missing validation predictions for a requested baseline seed in {artifacts}/variant_0")
    control = fits["0"]
    ridge = {}
    for seed, fit in control.items():
        loss, correct = game_metrics(fit.base_logits, fit.wins)
        ridge[seed] = {"log_loss": float(loss.mean()), "accuracy": float(correct.mean())}
    labels = pd.concat([pd.Series(fit.wins, index=fit.ids) for fit in control.values()])
    if labels.groupby(level=0).nunique().max() > 1:
        raise ValueError("A game has different outcomes across validation splits")
    paired = PairedGames(control, draws, bootstrap_seed)
    for variant, completed in fits.items():
        first = next(iter(completed.values()))
        for seed, fit in completed.items():
            if fit.metadata["seed"] != seed or fit.metadata["variant"] != variant:
                raise ValueError(f"Unexpected seed or variant at {fit.directory}")
            for key in ("data_manifest_sha256", "game_order_sha256", "epochs", "batch_size", "learning_rate"):
                if fit.metadata[key] != control[seed].metadata[key]:
                    raise ValueError(f"Reference {key} differs for {fit.directory}")
            if (first.metadata["architecture"] != fit.metadata["architecture"]
                    or first.metadata["trainable_parameters"] != fit.metadata["trainable_parameters"]):
                raise ValueError(f"Inconsistent architecture for variant {variant}")
            pd.testing.assert_index_equal(fit.ids, control[seed].ids)
            np.testing.assert_array_equal(fit.wins, control[seed].wins)
            np.testing.assert_allclose(fit.base_logits, control[seed].base_logits, rtol=1e-8, atol=1e-8)
        row = rows[variant]
        row["architecture"] = first.metadata["architecture"]
        row["trainable_parameters"] = first.metadata["trainable_parameters"]
        row["complete"] = set(completed) == set(seeds)
        if row["complete"]:
            row["log_loss"] = float(np.mean([fit.loss.mean() for fit in completed.values()]))
            row["accuracy"] = float(np.mean([fit.correct.mean() for fit in completed.values()]))
            for name, attr in [("log_loss_change", "loss"), ("accuracy_change", "correct")]:
                row[name] = paired.estimate({s: getattr(fit, attr) - getattr(control[s], attr)
                                             for s, fit in completed.items()})
    ranking = sorted((key for key, row in rows.items() if row["complete"]),
                     key=lambda key: (rows[key]["log_loss"], -rows[key]["accuracy"], key))
    leading_pair = None
    if len(ranking) >= 2:
        first, second = ranking[:2]
        differences = {s: fits[first][s].loss - fits[second][s].loss for s in seeds}
        leading_pair = {"first": first, "second": second, "log_loss_change": paired.estimate(differences)}
    contrasts = {}
    for left, right, detail in [
        ("1", "2", "Player width 64 vs. 32 with four 16-dimensional heads"),
        ("3", "1", "Eight 8-dimensional vs. four 16-dimensional heads at width 64"),
    ]:
        if left in ranking and right in ranking:
            difference = {s: fits[left][s].loss - fits[right][s].loss for s in seeds}
            contrasts[f"{left} minus {right}"] = {"description": detail, "log_loss_change": paired.estimate(difference)}
    return fits, paired, {
        "seeds": list(seeds), "unique_validation_games": len(labels.index.unique()),
        "bootstrap_draws": draws, "bootstrap_seed": bootstrap_seed, "ranking": ranking, "variants": rows,
        "contrasts": contrasts, "leading_pair": leading_pair,
        "ridge": {"fits": ridge, **{k: float(np.mean([v[k] for v in ridge.values()])) for k in ("log_loss", "accuracy")}},
    }


def matchups_after_shift(stints, teams):
    """Return original and alternate cross-team seconds, shifting only away Q4 time."""
    starts = stints.start_tenths.to_numpy(dtype=np.int64)
    ends = stints.end_tenths.to_numpy(dtype=np.int64)
    q4_start, q4_end, shift = 21600, 28800, 3600
    if (starts[0] != 0 or ends[-1] < q4_end or np.any(ends <= starts)
            or not np.array_equal(starts[1:], ends[:-1])):
        raise ValueError(f"Invalid stint coverage for game {stints.game_id.iloc[0]}")
    home, away = teams["home"], teams["away"]
    actual = home.T @ ((ends - starts)[:, None] * away)
    # Include the shifted start of Q4 even if no substitution occurred there.
    q4_starts = np.r_[q4_start, starts[(starts >= q4_start) & (starts < q4_end)]]
    shifted_starts = q4_start + (q4_starts - q4_start + shift) % (q4_end - q4_start)
    edges = np.unique(np.r_[starts, q4_start, q4_end, shifted_starts, ends[-1]])
    left = edges[:-1]
    away_time = left.copy()
    inside = (left >= q4_start) & (left < q4_end)
    away_time[inside] = q4_start + (left[inside] - q4_start - shift) % (q4_end - q4_start)
    home_stint = np.searchsorted(starts, left, side="right") - 1
    away_stint = np.searchsorted(starts, away_time, side="right") - 1
    shifted = home[home_stint].T @ (np.diff(edges)[:, None] * away[away_stint])
    for axis in (0, 1):
        np.testing.assert_array_equal(actual.sum(axis), shifted.sum(axis))
    return actual / 10, shifted / 10


def shifted_validation(data_dir, stints_path, ids):
    """Prepare validation inputs and a checked Q4 rotation shift once per split."""
    from nba_lineup_demo.data.overlap import LINEUP_COLUMNS
    from nba_lineup_demo.models.coplay import ATTENTION_INPUTS

    with np.load(data_dir / "validation.npz", allow_pickle=False) as arrays:
        data_ids = pd.Index(arrays["game_id"].reshape(-1), name="game_id")
        order = data_ids.get_indexer(ids)
        if len(data_ids) != len(ids) or (order < 0).any():
            raise ValueError(f"Prepared validation IDs differ from saved predictions at {data_dir}")
        inputs = {key: arrays[key][order] for key in ATTENTION_INPUTS}
        wins = arrays["home_win"].reshape(-1)[order].astype(bool)
    selection = [("game_id", "in", ids.tolist())]
    rosters = pd.read_parquet(data_dir / "rosters.parquet", filters=selection,
                              columns=["game_id", "side", "slot", "player_id"])
    rosters = rosters.sort_values("slot").groupby(["game_id", "side"])
    columns = ["game_id", "start_tenths", "end_tenths", *LINEUP_COLUMNS["home"], *LINEUP_COLUMNS["away"]]
    stints = pd.read_parquet(stints_path, columns=columns, filters=selection)
    stints = stints.sort_values(["game_id", "start_tenths"]).groupby("game_id")
    cross = inputs["cross_coplay"]
    shifted = np.empty_like(cross)
    for i, game_id in enumerate(ids):
        game = stints.get_group(game_id)
        teams = {}
        for side in ("home", "away"):
            roster = rosters.get_group((game_id, side))
            np.testing.assert_array_equal(roster.slot, np.arange(len(roster)))
            slots = pd.Index(roster.player_id).get_indexer(game[LINEUP_COLUMNS[side]].to_numpy().ravel())
            if np.any(slots < 0):
                raise ValueError(f"Unrecognized player in {game_id}")
            lineup = np.zeros((len(game), cross.shape[-1]), dtype=np.int64)
            lineup[np.arange(len(game))[:, None], slots.reshape(-1, 5)] = 1
            np.testing.assert_array_equal(lineup.sum(axis=1), np.full(len(game), 5))
            teams[side] = lineup
        observed, shifted[i] = matchups_after_shift(game, teams)
        np.testing.assert_array_equal(observed.astype(cross.dtype), cross[i])
    return inputs, wins, shifted


def head_agreement_counts(diagnostic):
    weights = np.asarray(diagnostic["attention_weights"])
    mask = np.asarray(diagnostic["pair_mask"], dtype=bool)
    eligible = mask.sum(axis=-1) >= 2
    # argmax picks the first eligible slot on an exact tie.
    top = np.where(mask[:, None], weights, -np.inf).argmax(axis=-1)
    left, right = np.triu_indices(top.shape[1], k=1)
    equal = (top[:, left] == top[:, right]) & eligible[:, None]
    return equal.sum(axis=(0, 2)), int(eligible.sum())


def probe(fit, inputs, wins, shifted, batch_size):
    import keras
    from nba_lineup_demo.models.coplay import inspect_attention
    from . import model as _model  # Register trusted experimental layers before loading.
    from .head_overlap import query_subspace_overlap

    model = keras.saving.load_model(fit.directory / "model.keras", compile=False, safe_mode=True)
    subspaces = query_subspace_overlap(model.get_layer("coplay_backbone"))
    np.testing.assert_array_equal(wins, fit.wins)
    original, changed = [], []
    counts = {stage: {"pairs": 0, "queries": 0} for stage in ("teammate", "opponent")}
    for start in range(0, len(wins), batch_size):
        section = slice(start, start + batch_size)
        batch = {name: value[section] for name, value in inputs.items()}
        original.append(np.asarray(model(batch, training=False)["total_logit"]).ravel())
        changed.append(np.asarray(model({**batch, "cross_coplay": shifted[section]},
                                        training=False)["total_logit"]).ravel())
        diagnostic = inspect_attention(model, batch)
        for stage, tally in counts.items():
            for side in ("home", "away"):
                pairs, queries = head_agreement_counts(diagnostic[f"{side}_{stage}"])
                tally["pairs"] += pairs
                tally["queries"] += queries
    original, changed = (np.concatenate(parts).astype(float) for parts in (original, changed))
    np.testing.assert_allclose(original, fit.logits, rtol=5e-5, atol=5e-5)
    observed_loss, observed_correct = game_metrics(original, wins)
    new_loss, new_correct = game_metrics(changed, wins)
    probability_change = np.exp(-np.logaddexp(0, -changed)) - np.exp(-np.logaddexp(0, -original))
    agreements = {}
    for stage, tally in counts.items():
        if tally["queries"] == 0:
            raise ValueError(f"No multi-eligible attention queries for {stage}")
        rates = tally["pairs"] / tally["queries"]
        agreements[stage] = {
            "eligible_queries": tally["queries"], "mean_pair_agreement": float(np.mean(rates)),
            "agreement_by_head_pair": rates.tolist(),  # upper triangle, in (0,1), (0,2), ... order
        }
    values = {
        "shifted_loss": new_loss, "shifted_accuracy": new_correct,
        "log_loss_change": new_loss - observed_loss, "accuracy_change": new_correct - observed_correct,
        "mean_probability_change": probability_change, "mean_absolute_probability_change": abs(probability_change),
        "winner_changed": (new_correct != observed_correct).astype(float),
    }
    return values, agreements, subspaces


def diagnostics(fits, paired, summary, data_template, stints, batch_size, finalists):
    selected = ["0", *[key for key in summary["ranking"] if key != "0"][:finalists]]
    # These interventions directly address head overlap and the effect of the
    # residual path on matchup sensitivity, regardless of their validation rank.
    selected.extend(key for key in ("2", "8a", "8b") if key in summary["ranking"] and key not in selected)
    by_variant = {key: {} for key in selected}
    results = {key: {"fits": {}} for key in selected}
    redistribution = {}
    for seed, control in fits["0"].items():
        data_dir = Path(data_template.format(seed=seed))
        inputs, wins, shifted = shifted_validation(data_dir, stints, control.ids)
        original = inputs["cross_coplay"]
        redistribution[seed] = float(np.mean(abs(original - shifted).sum((1, 2)) / (2 * original.sum((1, 2)))))
        for key in selected:
            values, heads, subspaces = probe(fits[key][seed], inputs, wins, shifted, batch_size)
            by_variant[key][seed] = values
            results[key]["fits"][seed] = {**{name: float(array.mean()) for name, array in values.items()},
                                          "heads": heads, "query_subspaces": subspaces}
            print(f"Scored Q4 and attention for variant {key}, seed {seed}", flush=True)
    for key, split_values in by_variant.items():
        row = results[key]
        for name in next(iter(split_values.values())):
            by_seed = {seed: values[name] for seed, values in split_values.items()}
            row[name] = paired.estimate(by_seed)
        row["head_agreement"] = {
            stage: float(np.mean([fit["heads"][stage]["mean_pair_agreement"] for fit in row["fits"].values()]))
            for stage in ("teammate", "opponent")
        }
        row["query_subspaces"] = {}
        for stage in ("teammate", "opponent"):
            valid = [fit["query_subspaces"][stage] for fit in row["fits"].values()
                     if fit["query_subspaces"][stage]["valid_pairs"]]
            row["query_subspaces"][stage] = {
                name: float(np.mean([item[name] for item in valid])) if valid else None
                for name in ("mean_pair_overlap", "random_subspace_reference")
            }
    return {"variants": results, "mean_share_pair_seconds_moved_by_seed": redistribution}


def interval(estimate, scale=1.0, places=4):
    numbers = [format(estimate[key] * scale, f"+.{places}f") for key in ("mean", "lower", "upper")]
    return f"{numbers[0]} [{numbers[1]}, {numbers[2]}]"


def render(summary):
    rows = summary["variants"]
    seeds = summary["seeds"]
    ranking = summary["ranking"]
    baseline = rows["0"]
    ridge = summary["ridge"]
    games = ", ".join(f"{baseline['fits'][s]['games']:,} for seed {s}" for s in seeds)
    report = [
        "# Whole-game capacity experiments", "",
        f"The study used separate random game splits with {games} in validation. Across the splits, "
        f"{summary['unique_validation_games']:,} distinct games appeared in validation. Each split drew from "
        "the same nine-season cohort and used prior-season player profiles and observed game rotations.", "",
        "## Validation results", "",
        f"The frozen ridge alone scored **{ridge['log_loss']:.4f} log loss** and "
        f"**{100 * ridge['accuracy']:.2f}% accuracy** on these games. Variant 0 refits the demo architecture "
        f"on this study's splits and scores **{baseline['log_loss']:.4f}** and **{100 * baseline['accuracy']:.2f}%**. "
        "The selected demo's 72.99% test accuracy uses a different training cohort and profile policy. "
        "[Comparison on the demo's original splits](DEMO_COMPARISON.md)", "",
        "The table ranks models by mean validation log loss. Each seed contributes one fitted model "
        "and receives equal weight. Accuracy breaks an exact tie. Changes are relative to variant 0. "
        "A negative loss change or positive accuracy change favors the variant.", "",
        "| Rank | ID | Model | Trainable parameters | Log loss | Accuracy | Loss change [95% CI] | Accuracy change, pp [95% CI] |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for rank, key in enumerate(ranking, 1):
        row = rows[key]
        report.append(
            f"| {rank} | {key} | {row['architecture']['description']} | {row['trainable_parameters']:,} | "
            f"{row['log_loss']:.4f} | {100 * row['accuracy']:.2f}% | "
            f"{interval(row['log_loss_change'])} | {interval(row['accuracy_change'], 100, 2)} |"
        )
    leaders = summary["leading_pair"]
    if leaders:
        report.extend([
            "", f"The two lowest-loss models were variants {leaders['first']} and {leaders['second']}. "
            f"Their paired log-loss difference (first minus second) was "
            f"{interval(leaders['log_loss_change'])}. The 95% interval treats this choice of models as fixed.",
        ])
    report.extend([
        "", f"Intervals use {summary['bootstrap_draws']:,} paired bootstrap draws of unique validation game IDs. "
        "Whenever a game appears in multiple splits, the bootstrap resamples it jointly across those fits. "
        "Each interval is conditional on the fitted checkpoints. Choosing both epochs and variants on these "
        "validation results can make the winning score optimistic.", "",
    ])
    if summary["contrasts"]:
        report.extend([
            "## Width and head count", "",
            "Both comparisons were specified before ranking. A negative value favors the first variant.", "",
            "| Variants | Comparison | Paired log-loss change [95% CI] |", "|:---|:---|---:|",
        ])
        for pair, contrast in summary["contrasts"].items():
            report.append(f"| {pair} | {contrast['description']} | {interval(contrast['log_loss_change'])} |")
        report.append("")
    report.extend([
        "## Individual fits", "",
        "Each cell gives validation log loss, accuracy and selected epoch. Epoch 0 uses the initial ridge "
        "prediction before learning any co-play correction.", "",
        "| ID | " + " | ".join(f"Seed {s}" for s in seeds) + " |",
        "|:---|" + "---:|" * len(seeds),
        "| Ridge | " + " | ".join(f"{ridge['fits'][s]['log_loss']:.4f}, {100 * ridge['fits'][s]['accuracy']:.2f}%"
                                   for s in seeds) + " |",
    ])
    for key, row in rows.items():
        cells = []
        for seed in seeds:
            fit = row["fits"].get(seed)
            cells.append(f"{fit['log_loss']:.4f}, {100 * fit['accuracy']:.2f}%, ep. {fit['selected_epoch']}"
                         if fit else "pending")
        report.append(f"| {key} | " + " | ".join(cells) + " |")
    if "diagnostics" in summary:
        diagnostics = summary["diagnostics"]
        moved = 100 * np.mean(list(diagnostics["mean_share_pair_seconds_moved_by_seed"].values()))
        report.extend([
            "", "## Fourth-quarter matchups", "",
            "We shifted the away rotation forward by six minutes, wrapping within the fourth quarter. "
            "Player minutes, teammate lineups, the other quarters and overtime stayed fixed. "
            f"This reassigned {moved:.2f}% of all opponent-pair seconds on average. The same validation "
            "games were rescored using the original outcome labels. This tests prediction sensitivity "
            "to which opponents shared the floor. It cannot estimate what the score would have been "
            "under a different rotation.", "",
            "The comparison covers the control, the leading challengers, and the completed head-width "
            "and skip interventions (2, 8a and 8b). "
            "Probability and accuracy changes use percentage points. The absolute probability change "
            "shows how far a typical prediction moved, averaged over games.", "",
            "| ID | Shifted log loss | Shifted accuracy | Loss change [95% CI] | Accuracy change, pp [95% CI] | "
            "Mean home win probability change, pp | Mean absolute change, pp | Winner flipped |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for key, result in diagnostics["variants"].items():
            report.append(
                f"| {key} | {result['shifted_loss']['mean']:.4f} | {100 * result['shifted_accuracy']['mean']:.2f}% | "
                f"{interval(result['log_loss_change'])} | {interval(result['accuracy_change'], 100, 2)} | "
                f"{100 * result['mean_probability_change']['mean']:+.2f} | "
                f"{100 * result['mean_absolute_probability_change']['mean']:.2f} | "
                f"{100 * result['winner_changed']['mean']:.2f}% |"
            )
        report.extend([
            "", "## Where attention heads agree", "",
            "On the observed rotations, we measured how often two different heads assigned their highest "
            "attention weight to the same player. We included both teams, required at least two eligible "
            "players per query and kept self-attention when eligible. Each pair of distinct heads "
            "received equal weight within a fit. Heads can use overlapping features even when they "
            "select different players.", "",
            "| ID | Teammate heads agree | Opponent heads agree |",
            "|:---|---:|---:|",
        ])
        for key, result in diagnostics["variants"].items():
            heads = result["head_agreement"]
            report.append(f"| {key} | {100 * heads['teammate']:.2f}% | {100 * heads['opponent']:.2f}% |")
        report.extend([
            "", "The query projection gives a second measure of overlap. For each head pair we compare the "
            "directions in the learned player representation that their query weights use. Zero means "
            "orthogonal subspaces and one means both heads span the same subspace. "
            "The geometric reference is the expected overlap of random independent subspaces with "
            "the same ranks and player width. The measured directions are mixtures of the original "
            "player statistics learned by the encoder.", "",
            "| ID | Teammate query overlap | Random reference | Opponent query overlap | Random reference |",
            "|:---|---:|---:|---:|---:|",
        ])
        for key, result in diagnostics["variants"].items():
            values = [result["query_subspaces"][stage][measure] for stage in ("teammate", "opponent")
                      for measure in ("mean_pair_overlap", "random_subspace_reference")]
            cells = ["undefined" if value is None else f"{value:.3f}" for value in values]
            report.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--data-template", help="Prepared data directory, e.g. path/to/data/seed_{seed}")
    parser.add_argument("--stints", type=Path, default=DEFAULT_STINTS)
    parser.add_argument("--bootstrap-draws", type=int, default=4000)
    parser.add_argument("--bootstrap-seed", type=int, default=307)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--finalists", type=int, default=2,
                        help="Number of top challengers to probe in addition to 0, 2, 8a and 8b")
    parser.add_argument("--ranking-only", action="store_true", help="Summarize saved predictions and skip inference")
    parser.add_argument("--json", type=Path, help="Save metrics, intervals and individual fit results")
    parser.add_argument("--report", type=Path, help="Write Markdown results to this path")
    args = parser.parse_args()
    if min(args.bootstrap_draws, args.batch_size) <= 0 or args.finalists < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive bootstrap draws and batch size, nonnegative finalist count and unique seeds")
    fits, paired, summary = compare(args.artifacts, args.seeds, args.bootstrap_draws, args.bootstrap_seed)
    if not args.ranking_only:
        template = args.data_template or str(args.artifacts / "data/seed_{seed}")
        summary["diagnostics"] = diagnostics(fits, paired, summary, template, args.stints, args.batch_size, args.finalists)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report = render(summary)
    if args.report:
        args.report.write_text(report)
    else:
        print(report)


if __name__ == "__main__":
    main()
