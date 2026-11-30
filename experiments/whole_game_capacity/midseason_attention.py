"""Measure native attention-head concentration on comparable active player rows."""

import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention


def _row_metrics(weights, eligible_counts):
    # Axes are active player row, head, and eligible or padded key slot.
    weights = weights.astype(np.float64, copy=False)
    peaks = weights.max(axis=-1)
    logs = np.log(weights, out=np.zeros_like(weights), where=weights > 0)
    entropy = -(weights * logs).sum(axis=-1) / np.log(eligible_counts[:, None])
    consensus_peaks = weights.mean(axis=1).max(axis=-1)
    return peaks, entropy, consensus_peaks


def _summarize(chunks):
    peaks, entropy, consensus = [np.concatenate(values) for values in zip(*chunks, strict=True)]
    if not peaks.size:
        raise ValueError("Expected at least one player row with two eligible keys")
    return {
        "player_rows": len(peaks),
        "head_rows": peaks.size,
        "heads": peaks.shape[1],
        "mean_top_weight": float(peaks.mean()),
        "rows_over_99pct": float((peaks > .99).mean()),
        "mean_normalized_entropy": float(entropy.mean()),
        "mean_top_weight_by_head": peaks.mean(axis=0).tolist(),
        "rows_over_99pct_by_head": (peaks > .99).mean(axis=0).tolist(),
        "head_mean_consensus_top_weight": float(consensus.mean()),
    }


def measure(models, data, *, pool_ensemble=True, compare_teammate_overlap=False):
    """Return per-stage sharpness of each checkpoint and optionally pool the standalone heads.

    The ensemble's head order is the standalone model's four heads followed by
    the replica's four. Consensus is an additional diagnostic across heads for
    the same player; the ensemble predictor averages game probabilities.
    The optional teammate comparison uses each query's normalized eligible shared seconds.
    """
    if not models or not len(data["game_id"]):
        raise ValueError("Expected at least one model and a nonempty panel")
    if pool_ensemble and set(models) not in ({"standalone", "replica"}, {"standalone", "replica", "hybrid"}):
        raise ValueError("Pooling requires the standalone and replica checkpoints and an optional hybrid")
    stages = ("teammate", "opponent")
    names = (*models, "ensemble") if pool_ensemble else models
    chunks = {name: {stage: [] for stage in stages} for name in names}
    overlap_peaks = []
    overlap_distance = {name: [] for name in names} if compare_teammate_overlap else {}
    for start in range(0, len(data["game_id"]), 64):
        batch = {k: data[k][start:start + 64] for k in ATTENTION_INPUTS}
        diagnostics = {name: inspect_attention(model, batch) for name, model in models.items()}
        for side, opposite in (("home", "away"), ("away", "home")):
            active = batch[f"{side}_weights"] > 0
            cross = batch["cross_coplay"] if side == "home" else batch["cross_coplay"].swapaxes(-2, -1)
            for stage in stages:
                seconds = batch[f"{side}_coplay"] if stage == "teammate" else cross
                key_active = active if stage == "teammate" else batch[f"{opposite}_weights"] > 0
                eligible = (seconds > 0) & active[:, :, None] & key_active[:, None, :]
                np.testing.assert_array_equal(eligible.any(axis=-1), active)
                eligible_counts = eligible.sum(axis=-1)
                keep = eligible_counts >= 2
                rows = {}
                for name, details in diagnostics.items():
                    direction = details[f"{side}_{stage}"]
                    np.testing.assert_array_equal(direction["pair_mask"], eligible)
                    weights = np.asarray(direction["attention_weights"])
                    if weights.shape[1] != 4 or not np.isfinite(weights).all() or (weights < 0).any():
                        raise ValueError(f"Invalid attention weights for {name}, {side}, {stage}")
                    np.testing.assert_array_equal(np.where(eligible[:, None], 0, weights), 0)
                    np.testing.assert_allclose(weights.sum(axis=-1), np.broadcast_to(active[:, None], weights.shape[:-1]),
                                               atol=1e-6, rtol=0)
                    rows[name] = weights.swapaxes(1, 2)[keep]
                if pool_ensemble:
                    rows["ensemble"] = np.concatenate([rows["standalone"], rows["replica"]], axis=1)
                if compare_teammate_overlap and stage == "teammate":
                    np.testing.assert_array_equal(eligible.diagonal(axis1=-2, axis2=-1), active)
                    shared = np.where(eligible[keep], seconds[keep], 0).astype(np.float64)
                    shares = shared / shared.sum(axis=-1, keepdims=True)
                    overlap_peaks.append(shares.max(axis=-1))
                    for name, weights in rows.items():
                        distance = .5 * np.abs(weights - shares[:, None, :]).sum(axis=-1)
                        overlap_distance[name].append(distance)
                for name, weights in rows.items():
                    chunks[name][stage].append(_row_metrics(weights, eligible_counts[keep]))
    summaries = {name: {stage: _summarize(values) for stage, values in groups.items()}
                 for name, groups in chunks.items()}
    if compare_teammate_overlap:
        peaks = np.concatenate(overlap_peaks)
        for name, values in overlap_distance.items():
            summaries[name]["teammate"].update(overlap_only_mean_top_weight=float(peaks.mean()),
                                               overlap_only_max_weight=float(peaks.max()),
                                               mean_tv_from_overlap=float(np.concatenate(values).mean()))
    return summaries
