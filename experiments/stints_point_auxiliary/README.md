# Home and away point losses on shuffled stints

This experiment tests BCE outcome prediction with **home-only**, **away-only**,
and **combined home/away** Poisson point losses. It uses the existing six-season,
once-shuffled, inclusive ≥60-second stint cohort only. It does not use quarters
or chronological partitions, and never loads the 507 player-statistics tensors.

The shared eight-dimensional learned player vectors, player encoder, starting
context, and outcome head remain unchanged from the previous shuffled
`embeddings_context_no_l2` model. Home and away each receive a separate auxiliary
MLP (`72 → 32 → 1`, softplus rate), with predicted points = actual minutes × rate.
The two auxiliary heads are constructed after the probability network so the
original outcome model keeps its seed-specific initialization. All 30 fits
include both heads; inactive heads receive no loss gradient.

For each stint:

```text
y = 1 if H>A, 0.5 if H=A, otherwise 0
L = BCE(y, score) + alpha * auxiliary + embedding_L2

baseline: auxiliary = 0
home:     auxiliary = PoissonNLL(H; mean_home)
away:     auxiliary = PoissonNLL(A; mean_away)
combined: auxiliary = (PoissonNLL(H; mean_home) + PoissonNLL(A; mean_away)) / 2
```

The full likelihood includes `lgamma(count+1)` and valid zero-point outcomes.
Combined averages its terms to keep the overall auxiliary scale comparable.
No additional independent margin output or margin-Huber objective is added.
The final output remains expected home outcome credit, not outright win probability.

The weight grid is `0.01,0.1,1.0` for each of the three auxiliary families, plus
a fresh BCE-only control at alpha=0. Seeds `42,43,44` give **30 fits**. Models
share initial probability and auxiliary weights within each seed. Batch size
is 2,024, Adam learning rate 0.001, fixed training order, maximum 100 epochs,
patience 12 and min_delta 0.0001. Embedding L2 is zero, matching the previous
dev-selected shuffled model. The original ≥60-second split memberships stay fixed.

Checkpoints and auxiliary weights are selected using **dev outcome BCE**, not
combined training loss. All 30 checkpoints freeze before test labels are loaded.
The report compares common BCE, non-tied accuracy, score MSE, calibration and
identity reliance. Paired game-bootstrap intervals condition on the fitted
models. This reused exploratory test set is not a new final forecasting holdout.
Inactive auxiliary heads are not independently trained point predictors.

```bash
MPLCONFIGDIR=/tmp/stints_point_auxiliary_mpl .venv/bin/python -m unittest discover \
  -s experiments/stints_point_auxiliary/tests -v

MPLCONFIGDIR=/tmp/stints_point_auxiliary_mpl .venv/bin/python -u \
  -m experiments.stints_point_auxiliary.run
```

The runner fits the three controls first, then trains the three auxiliary
families in separate processes, with two TensorFlow threads per process. Use
`--sequential` for one process. Identical completed runs can resume; incompatible
configurations, changed training inputs and partial run directories are rejected
and preserved. `--no-test` leaves test evaluations pending and can later resume
with test evaluation enabled.

Artifacts include frozen probability-only `best.keras`, synchronized
`best_multitask.keras`, initial vectors, vocabulary, source hashes, histories,
outcome and point predictions, dev identity perturbations, and
`outputs/shuffled_min60/RESULTS.md`, `CI.json`, `comparison.csv`, `overview.png`.

## Completed experiment

All 30 fits and final test evaluations completed. Auxiliary weights below were
selected using mean dev BCE, not test metrics. Values average seeds 42/43/44;
accuracy excludes actual tied stints. All rows retain the BCE primary loss.

| Auxiliary target | Selected alpha | Test outcome BCE | Test accuracy |
|---|---:|---:|---:|
| None (fresh control) | 0 | 0.689661 | 53.50% |
| Home points | 1 | 0.689396 | 53.67% |
| Away points | 0.1 | 0.689446 | 53.57% |
| Both, averaged | 1 | **0.688960** | 53.65% |

Combined also has the lowest mean dev BCE. Against the fresh control, its test
BCE change is −0.000701 (paired game-bootstrap 95% interval −0.001110 to
−0.000245). Its accuracy change is only +0.157 percentage points, with interval
−0.266 to +0.540 pp. This supports a small probabilistic-score improvement,
while a direction-accuracy gain remains uncertain. The intervals condition on
the fitted models and are unadjusted exploratory comparisons.

Selected-model dev masking effects increase from +0.003987 BCE for the control
to +0.004474 for combined, showing continued reliance on learned player IDs.
Vector magnitude or this perturbation alone does not establish player ability.

See [full results](outputs/shuffled_min60/RESULTS.md) and
[paired effects](outputs/shuffled_min60/CI.json).
