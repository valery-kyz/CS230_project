"""Decompose trained teammate attention scores on eligible player–head rows."""

from math import sqrt

import keras
import numpy as np
from keras import ops

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention, inspect_attention


def _softmax(scores):
    scaled = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return scaled / scaled.sum(axis=-1, keepdims=True)


def measure_score_gaps(model, panel):
    backbone = model.get_layer("coplay_backbone")
    block = backbone.teammate
    if block.overlap_weight_fraction:
        raise ValueError("This decomposition requires an unblended softmax")
    kernels = [v for projection in (block.query_projection, block.key_projection)
               for v in projection.trainable_weights if v.name == "kernel"]
    kernel_squared_norm = sum(np.square(np.asarray(v), dtype=np.float64).sum() for v in kernels)
    if not kernels:
        raise ValueError("Expected teammate projection kernels")

    chunks = []
    for start in range(0, len(panel["game_id"]), 64):
        batch = {k: panel[k][start:start + 64] for k in ATTENTION_INPUTS}
        diagnostic = inspect_attention(model, batch)
        for side in ("home", "away"):
            matrices = diagnostic[f"{side}_teammate"]
            seconds = batch[f"{side}_coplay"]
            active = batch[f"{side}_weights"] > 0
            eligible = active[:, :, None] & active[:, None, :] & (seconds > 0)
            np.testing.assert_array_equal(eligible, matrices["pair_mask"])
            keep = eligible.sum(axis=-1) >= 2
            valid = eligible[keep][:, None, :]
            content = np.asarray(matrices["scaled_dot_products"]).swapaxes(1, 2)[keep]
            prior = np.asarray(matrices["log_overlap_prior"])[keep][:, None, :]
            actual = np.asarray(matrices["attention_weights"]).swapaxes(1, 2)[keep]
            embeddings = backbone.projection(np.where(active[..., None], batch[side], 0.0))
            inputs = embeddings if block.score_input_norm is None else block.score_input_norm(embeddings)
            q = block._split_heads(block.query_projection(inputs))
            k = block._split_heads(block.key_projection(inputs))
            dot = ops.einsum("bqhd,bkhd->bhqk", q, k) / sqrt(q.shape[-1])
            np.testing.assert_allclose(np.asarray(dot).swapaxes(1, 2)[keep], content, rtol=1e-6, atol=1e-5)
            q_norm = np.linalg.norm(np.asarray(q)[keep], axis=-1)
            k_norm = np.linalg.norm(np.asarray(k)[keep], axis=-1)
            # Add in the trained model's dtype, then reconstruct softmax independently in float64.
            total = np.where(valid, content + prior, -np.inf).astype(np.float64)
            rebuilt = _softmax(total)
            np.testing.assert_allclose(rebuilt, actual, rtol=0, atol=5e-7)

            seconds = np.where(eligible, seconds, 0)[keep].astype(np.float64)
            overlap_only = seconds / seconds.sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(np.where(valid, np.exp(prior), 0)[:, 0], overlap_only, rtol=0, atol=5e-7)
            content_only = _softmax(np.where(valid, content, -np.inf).astype(np.float64))
            order = np.argsort(total, axis=-1, kind="stable")[..., -2:]
            # Both component differences use the same winner and runner-up as the total.
            total_gap = np.diff(np.take_along_axis(total, order, axis=-1), axis=-1)[..., 0]
            content_gap = np.diff(np.take_along_axis(content.astype(np.float64), order, axis=-1), axis=-1)[..., 0]
            prior_gap = np.diff(np.take_along_axis(prior.astype(np.float64), order, axis=-1), axis=-1)[..., 0]
            peaks = actual.max(axis=-1)
            row_l2 = np.square(actual, dtype=np.float64).sum(axis=-1)
            overlap_peak = np.broadcast_to(overlap_only.max(axis=-1)[:, None], peaks.shape)
            chunks.append(np.column_stack([a.ravel() for a in (
                total_gap, content_gap, prior_gap, peaks, content_only.max(axis=-1), overlap_peak, q_norm, k_norm, row_l2
            )]))

    gap, content_gap, prior_gap, peak, content_peak, overlap_peak, q_norm, k_norm, row_l2 = np.concatenate(chunks).T
    return {
        "rows": len(gap), "median_gap": float(np.median(gap)), "p90_gap": float(np.quantile(gap, .9)),
        "median_content_gap": float(np.median(content_gap)), "median_prior_gap": float(np.median(prior_gap)),
        "mean_peak": float(peak.mean()), "mean_content_only_peak": float(content_peak.mean()),
        "mean_overlap_only_peak": float(overlap_peak.mean()), "qk_kernel_norm": float(np.sqrt(kernel_squared_norm)),
        "median_q_norm": float(np.median(q_norm)), "median_k_norm": float(np.median(k_norm)),
        "mean_row_l2": float(row_l2.mean()),
    }


def original_encoder_probe(model, panel, seed=42):
    """Swap the original checkpoint's player projection and query/key projections independently."""
    trained = model.get_layer("coplay_backbone")
    keras.utils.set_random_seed(seed)
    _, probe_model = build_ridge_coplay_attention(panel["home"].shape[1], model.get_layer("ridge"))
    probe = probe_model.get_layer("coplay_backbone")
    initial_encoder = probe.projection.get_weights()
    cases = {"both_initial": measure_score_gaps(probe_model, panel)}
    probe.projection.set_weights(trained.projection.get_weights())
    cases["trained_encoder"] = measure_score_gaps(probe_model, panel)
    probe.projection.set_weights(initial_encoder)
    probe.teammate.query_projection.set_weights(trained.teammate.query_projection.get_weights())
    probe.teammate.key_projection.set_weights(trained.teammate.key_projection.get_weights())
    cases["trained_qk"] = measure_score_gaps(probe_model, panel)
    cases["both_trained"] = measure_score_gaps(model, panel)
    return cases
