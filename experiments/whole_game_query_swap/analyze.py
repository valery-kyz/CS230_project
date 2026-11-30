"""Exchange query vectors within each active roster in archived demo checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from nba_lineup_demo.inference import load_bundle
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention


HERE = Path(__file__).resolve().parent
ARCHIVE = (HERE.parents[1] / "project_demo/artifacts/fresh_keras_20261124T200940Z"
           / "results/opening-fill/9_seasons")
STAGES = ("teammate", "opponent")
METRICS = ("attention_moved", "top_player_changed", "guard_minus_center_to_center",
           "guard_minus_center_partner_ast_pct")
THIRD_PARTY_METRIC = "top_teammate_changed_excluding_both_queries"


def attention(logits, eligible):
    """Apply a recipient's eligibility mask, returning zero on empty rows."""
    masked = np.where(eligible, logits, -np.inf)
    maximum = masked.max(axis=-1, keepdims=True)
    weights = np.exp(masked - np.where(np.isfinite(maximum), maximum, 0))
    total = weights.sum(axis=-1, keepdims=True)
    return weights / np.where(total > 0, total, 1)


def average_comparisons(contrasts, valid, minutes):
    """Average pairs equally within each overlap row, then weight rows by minutes."""
    counts = valid.sum(axis=1)
    row_minutes = np.where(counts > 0, minutes, 0)
    if not row_minutes.sum():
        return np.full(contrasts.shape[0], np.nan)
    row_means = (contrasts * valid).sum(axis=-1) / np.maximum(counts, 1)
    return np.average(row_means, axis=-1, weights=row_minutes)


def query_swaps(scores, prior, mask, original, minutes, teammate):
    # Axes are head, original overlap row, query donor, candidate partner.
    swap_logits = scores[:, None, :, :] + prior[None, :, None, :]
    swapped = attention(swap_logits, mask[:, None, :])
    slots = np.arange(len(minutes))
    np.testing.assert_allclose(swapped[:, slots, slots], original, atol=2e-6, rtol=2e-6)
    valid = ((mask.sum(axis=-1) >= 2)[:, None] & (minutes > 0)[None, :]
             & (slots[:, None] != slots[None, :]))
    moved = 0.5 * np.abs(swapped - original[:, :, None, :]).sum(axis=-1)
    changed = swapped.argmax(axis=-1) != original.argmax(axis=-1)[:, :, None]
    metrics = [average_comparisons(moved, valid, minutes),
               average_comparisons(changed, valid, minutes)]
    third_party = None
    if teammate:
        other_slot = slots[:, None] != slots[None, :]
        other_keys = mask[:, None, :] & other_slot[:, None, :] & other_slot[None, :, :]
        have_choices = valid & (other_keys.sum(-1) >= 2)
        original_logits = scores[:, :, None, :] + prior[None, :, None, :]
        original_top = np.where(other_keys, original_logits, -np.inf).argmax(axis=-1)
        swapped_top = np.where(other_keys, swap_logits, -np.inf).argmax(axis=-1)
        third_party = average_comparisons(original_top != swapped_top, have_choices, minutes)
    return metrics, third_party, int(valid.sum())


def role_contrast(scores, prior, mask, minutes, donors, partners, teammate):
    """Compare a guard's query with a center's query on identical candidate keys."""
    guard, center = np.where(donors["guard"][:, None] & donors["center"][None, :])
    # Both queries see the same alternatives. Remove both possible self targets.
    eligible = np.repeat(mask[:, None, :], len(guard), axis=1)
    if teammate:
        pair = np.arange(len(guard))
        eligible[:, pair, guard] = False
        eligible[:, pair, center] = False
    eligible &= partners["position_known"]
    is_center = partners["center_listed"]
    valid = (eligible & is_center).any(-1) & (eligible & ~is_center).any(-1)
    if not valid.any():
        empty = np.full(scores.shape[0], np.nan)
        return empty, empty, 0
    guard_attn = attention(scores[:, None, guard, :] + prior[None, :, None, :], eligible)
    center_attn = attention(scores[:, None, center, :] + prior[None, :, None, :], eligible)
    diff = guard_attn - center_attn
    return (average_comparisons(diff @ is_center.astype(float), valid, minutes),
            average_comparisons(diff @ partners["assist_rate"], valid, minutes),
            int(valid.sum()))


def player_roles(profiles, minutes, state):
    names = state["feature_names"]
    active = minutes > 0
    guard, forward, center = (profiles[..., names.index("POSITION_" + p)] > 0.5 for p in "GFC")
    ast = names.index("advanced_AST_PCT")
    return {
        "guard": active & guard & ~center,
        "center": active & center & ~guard,
        "position_known": active & (guard | forward | center),
        "center_listed": center,
        "assist_rate": profiles[..., ast] * state["scales"][ast] + state["centers"][ast],
    }


def game_bootstrap(game_values, draws):
    # Each draw resamples complete games, keeping teams and heads paired.
    finite = np.isfinite(game_values)
    counts = finite[draws].sum(axis=1)
    samples = np.nansum(game_values[draws], axis=1) / np.maximum(counts, 1)
    lower, upper = np.nanpercentile(np.where(counts > 0, samples, np.nan), [2.5, 97.5], axis=0)
    return [
        {"mean": float(mean), "ci95": [float(lo), float(hi)], "games": int(n)}
        for mean, lo, hi, n in zip(np.nanmean(game_values, axis=0), lower, upper,
                                   finite.sum(axis=0), strict=True)
    ]


def analyze_seed(root, seed, n_boot):
    split = root / f"seed_{seed}"
    bundle = load_bundle(split / "run/ridge_coplay_attention")
    with np.load(split / "data/test.npz", allow_pickle=False) as data:
        inputs = {key: data[key] for key in ATTENTION_INPUTS}
        n_games = len(data["game_id"])
    roles = {side: player_roles(inputs[side], inputs[side + "_weights"], bundle.preprocessor)
             for side in ("home", "away")}
    team_results = {stage: [] for stage in STAGES}
    support = {stage: {"query_swaps": 0, "role_pairs": 0, "role_team_games": 0}
               for stage in STAGES}
    for start in range(0, n_games, 32):
        batch = {key: value[start:start + 32] for key, value in inputs.items()}
        info = inspect_attention(bundle.model, batch)
        for stage in STAGES:
            sides = []
            for side, other in (("home", "away"), ("away", "home")):
                diagnostic = {key: np.asarray(value) for key, value in info[f"{side}_{stage}"].items()}
                side_results = []
                for i, minutes in enumerate(batch[side + "_weights"]):
                    scores = diagnostic["scaled_dot_products"][i]
                    prior = diagnostic["log_overlap_prior"][i]
                    mask = diagnostic["pair_mask"][i]
                    metrics, third_party, swaps = query_swaps(
                        scores, prior, mask, diagnostic["attention_weights"][i], minutes,
                        stage == "teammate")
                    partner_side = side if stage == "teammate" else other
                    donors, partners = ({key: value[start + i] for key, value in roles[s].items()}
                                        for s in (side, partner_side))
                    center, assist, pairs = role_contrast(
                        scores, prior, mask, minutes, donors, partners, stage == "teammate")
                    support[stage]["query_swaps"] += swaps
                    support[stage]["role_pairs"] += pairs
                    support[stage]["role_team_games"] += int(pairs > 0)
                    metrics.extend([center, assist])
                    if third_party is not None:
                        metrics.append(third_party)
                    side_results.append(metrics)
                sides.append(side_results)
            sides = np.asarray(sides)
            count = np.isfinite(sides).sum(axis=0)
            means = np.nansum(sides, axis=0) / np.maximum(count, 1)
            team_results[stage].extend(np.where(count > 0, means, np.nan))
    draws = np.random.default_rng(230).integers(n_games, size=(n_boot, n_games))
    summary = {"test_games": n_games, "support": support}
    for stage, values in team_results.items():
        names = (*METRICS, THIRD_PARTY_METRIC) if stage == "teammate" else METRICS
        summary[stage] = {metric: game_bootstrap(np.asarray(values)[:, i], draws)
                          for i, metric in enumerate(names)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    results = {"model": "ridge_coplay_attention", "partition": "test",
               "game_bootstrap_draws": args.bootstrap, "splits": {}}
    for seed in args.seeds:
        results["splits"][seed] = analyze_seed(args.archive, seed, args.bootstrap)
        print(f"Analyzed split {seed}", flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
