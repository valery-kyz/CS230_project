"""Evaluate receiver choices against overlap and pre-game training-pair frequencies."""

import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention


def head_scores(model, data):
    if {tensor.name for tensor in model.inputs} != set(ATTENTION_INPUTS):
        raise ValueError("Serving model requires unexpected inputs")
    batches = []
    for i in range(0, len(data["game_id"]), 128):
        inputs = {k: data[k][i:i + 128] for k in ATTENTION_INPUTS}
        out = inspect_attention(model, inputs)
        sides = []
        for side in ("home", "away"):
            d = out[f"{side}_teammate"]
            score = np.asarray(d["scaled_dot_products"]) + np.asarray(d["log_overlap_prior"])[:, None]
            sides.append(score)
        batches.append(np.stack(sides, axis=1))
    return np.concatenate(batches)


def score_recipients(scores, mask, labels):
    """Event-weighted top-1 (fractional credit for ties) and exact log loss in nats."""
    if np.any(labels[~mask]) or not labels.sum():
        raise ValueError("Unexpected assist labels or receiver mask")
    rows = labels.sum(-1) > 0
    logits = np.where(mask[rows], scores[rows].astype(float), -np.inf)
    counts = labels[rows]
    log_p = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    ties = logits == logits.max(-1, keepdims=True)
    credit = (ties * counts).sum(-1) / ties.sum(-1)
    events = int(counts.sum())
    loss = -(counts * np.where(counts > 0, log_p, 0.)).sum()
    return {"events": events, "top1": float(credit.sum() / events), "log_loss": float(loss / events),
            "mean_top_weight_labeled_rows": float(np.exp(log_p.max(-1)).mean())}


def masks(data):
    overlap = np.stack((data["home_coplay"], data["away_coplay"]), axis=1)
    active = np.stack((data["home_weights"], data["away_weights"]), axis=1) > 0
    eligible = (overlap > 0) & active[..., None] & active[..., None, :]
    return overlap, eligible, eligible & ~np.eye(overlap.shape[-1], dtype=bool)


def history_table(train_pairs, dates):
    h = train_pairs.merge(dates[["game_id", "game_date"]], on="game_id", validate="many_to_one")
    h = h.groupby(["passer", "scorer", "game_date"], as_index=False)["count"].sum().sort_values("game_date")
    h["past"] = h.groupby(["passer", "scorer"])["count"].cumsum()
    return h


def benchmarks(data, labels, rosters, dates, past):
    overlap, _, eligible = masks(data)
    weights = np.where(eligible, overlap, 0.)
    share = weights / np.maximum(weights.sum(-1, keepdims=True), 1.)
    keys = pd.MultiIndex.from_product([data["game_id"], ("home", "away")], names=["game_id", "side"])
    slots = rosters.pivot(index=["game_id", "side"], columns="slot", values="player_id").reindex(
        index=keys, columns=range(overlap.shape[-1])).fillna(-1).to_numpy(dtype="int64").reshape(overlap.shape[:-1])
    g, side, p, s = np.nonzero(eligible)
    rows = pd.DataFrame({"passer": slots[g, side, p], "scorer": slots[g, side, s],
                         "game_date": dates.loc[data["game_id"][g]].to_numpy(),
                         "edge": np.arange(len(g))}).sort_values("game_date")
    if (rows[["passer", "scorer"]] <= 0).any().any():
        raise ValueError("Missing eligible player in roster")
    found = pd.merge_asof(rows, past, on="game_date", by=["passer", "scorer"], direction="backward",
                          allow_exact_matches=False).sort_values("edge")
    mass = 10 * share.astype(float)
    mass[g, side, p, s] += found.past.fillna(0).to_numpy()
    return {name: score_recipients(np.log(np.where(eligible, values, 1.)), eligible, labels)
            for name, values in (("shared_minutes", share), ("prior_pair_history", mass))}
