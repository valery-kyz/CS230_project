"""Compare the query directions available to different heads in a fitted block.

The query kernel maps the learned player representation into each head. Its
column span records directions the head can read. This statistic ignores bias,
direction strength, observed player vectors and the key/value projections. It
therefore cannot identify particular raw player statistics or establish how
often these directions influenced predictions.
"""

from itertools import combinations
from math import sqrt

import numpy as np


def _kernel_overlap(kernel, heads):
    kernel = np.asarray(kernel)
    if kernel.ndim != 2 or heads < 1 or kernel.shape[1] % heads:
        raise ValueError("Expected a query kernel with equally sized head projections")
    width = kernel.shape[0]
    bases = []
    # Apply the usual matrix-rank tolerance at the weights' stored precision.
    # Compute the bases and their inner products in float64 for accuracy.
    epsilon = np.finfo(kernel.dtype).eps
    for head in np.split(kernel, heads, axis=1):
        left, singular, _ = np.linalg.svd(head.astype(np.float64), full_matrices=False)
        rank = np.count_nonzero(singular > max(head.shape) * epsilon * singular[0])
        bases.append(left[:, :rank])

    overlaps, references = [], []
    for first, second in combinations(bases, 2):
        rank_product = first.shape[1] * second.shape[1]
        if rank_product == 0:
            continue
        # Squared cosines of the principal angles, normalized for unequal ranks.
        denominator = sqrt(rank_product)
        overlap = np.sum((first.T @ second) ** 2) / denominator
        overlaps.append(float(np.clip(overlap, 0.0, 1.0)))
        # Two independent, uniformly oriented subspaces in the same player space.
        references.append(denominator / width)
    return {
        "player_width": width,
        "head_ranks": [basis.shape[1] for basis in bases],
        "valid_pairs": len(overlaps),
        "total_pairs": heads * (heads - 1) // 2,
        "mean_pair_overlap": float(np.mean(overlaps)) if overlaps else None,
        "random_subspace_reference": float(np.mean(references)) if references else None,
    }


def query_subspace_overlap(backbone):
    """Summarize query-kernel subspace overlap for each of the two co-play blocks."""
    from nba_lineup_demo.models.attention import HEADS

    result = {}
    for stage in ("teammate", "opponent"):
        block = getattr(backbone, stage)
        # The demo block uses a module constant. Capacity blocks store the count.
        heads = getattr(block, "heads", HEADS)
        result[stage] = _kernel_overlap(block.query_projection.kernel, heads)
    return result
