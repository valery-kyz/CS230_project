# Shared-weight stint scoring: loss comparison

This isolated Keras/TensorFlow experiment compares three training objectives on
all **232,656 stints from 2020–21 through 2025–26**, with **2,024 examples per
minibatch**. Each objective is run on both the historical partition and the
existing seeded, once-shuffled stint partition: six matched runs in total.

The latest follow-up excludes stints shorter than 60 seconds; its commands and
retained cohort are documented under [the duration-filtered comparison](#follow-up-exclude-stints-shorter-than-60-seconds).

## Architecture

For each player, concatenate the existing 507 normalized fixed features with an
8-dimensional learned identity embedding. A shared player MLP (`515 → 64 → 32`,
ReLU) processes all ten players. Mean pooling produces one vector per team.
The same scorer (`65 → 32 → 1`, ReLU then softplus) processes the contexts
`[home, away, 1]` and `[away, home, 0]`. Predicted points equal the positive
points-per-minute output times the actual stint minutes. Margin is always
derived as predicted home minus predicted away, never an independent output.

Identity embeddings have L2 regularization `1e-4`. The identity vocabulary is
fitted on the training partition only; unseen players receive a zero identity
vector while retaining their fixed statistics. The two teams share embedding,
encoder, and scorer weights. Reordering players within a lineup leaves its
prediction unchanged.

This is a prediction conditional on realized duration. A forecast before the
stint needs an assumed or predicted duration.

## Objectives

Let `t` be **actual minutes**, `H,A` observed stint point totals, and `μH,μA`
predicted point totals. Define `eH=H−μH`, `eA=A−μA`, `eD=eH−eA`, and
`s=sqrt(max(t, 0.25))`. The 15-second floor is used **only to scale Huber
residuals**; it does not change exposure in the network or count likelihoods.
Huber has `delta=1.5` in these scaled units.

| Objective | Home/away terms | Common margin term |
|---|---|---|
| `duration_huber` | `Huber(eH/s) + Huber(eA/s)` | `Huber(eD/s)` |
| `poisson` | `PoissonNLL(H; μH) + PoissonNLL(A; μA)` | `Huber(eD/s)` |
| `negative_binomial` | `NBNLL(H; μH,r) + NBNLL(A; μA,r)` | `Huber(eD/s)` |

Each row's three components are summed with default coefficients `1,1,1`, then
averaged across stints; embedding regularization is added during optimization.
Every objective therefore trains home points, away points, and their difference.
The common signed margin auxiliary keeps the comparison controlled. A count
likelihood cannot be applied directly to a potentially negative margin.
These are composite objectives, not three independent outcome likelihoods.
Their raw training-loss values are not comparable across objective families.

Poisson and NB include the full likelihood constants, handle observed zeros,
and use point totals rather than noisy points-per-minute labels. For NB,
`r=t*κ`, where one shared positive concentration per minute `κ` is learned,
starting at `2`. Its conditional variance is `μ + μ²/r`; at a fixed scoring
rate this scales linearly with duration. Fitted dispersion is saved with the
corresponding best network checkpoint. Count log-probabilities use float64
intermediates for numerical stability.

The floor prevents arbitrarily large short-stint residual scaling; it does not
eliminate irreducible scoring noise. Huber clips large residual influence but
can bias expected points for sparse, asymmetric counts. The auxiliary margin
term likewise changes a pure likelihood objective. No additional short-stint
sample weights or rows are removed in this comparison.

## Matched protocol

- Historical data: `project/data/processed/stints_6seasons_unfiltered_features_v2`.
  Train ends November 7, 2025; dev ends January 30, 2026; later games form test.
- Shuffled data: `project/data/processed/stints_6seasons_shuffled_once_seed43`.
  One saved permutation of all stints precedes the split. Normalization was
  refitted on the new training profiles. Stints from one game may cross splits.
- Both use 195,081 training / 18,882 dev / 18,693 test examples. Training order
  stays fixed for both policies; there is no additional per-epoch shuffle.
- Initialization seed `42`, Adam learning rate `0.001`, up to 100 epochs,
  patience `12`, and identical initial network weights within each split policy.
- Checkpoint selection and early stopping use **unweighted dev joint MSE**:
  `(home_MSE + away_MSE + difference_MSE) / 3`, shared across all objectives.
- Training reads only train/dev labels and tensors. Full split-identity audits
  are checked independently. The matrix runner evaluates test only after all
  six checkpoints have been selected using dev.

The source feature manifest declares **same-season final statistics**. Both
policies are retrospective evaluations, including the chronological partition;
they do not establish forecasting performance with strictly pregame features.
The random stint partition measures a different kind of generalization from
the chronological partition. A single-seed comparison is exploratory.

## Run

Use the existing experiment environment (dependencies are shared with
`experiments/stints_attention_regression/requirements.txt`):

```bash
MPLCONFIGDIR=/tmp/stints_shared_mlp_mpl .venv/bin/python -m unittest discover \
  -s experiments/stints_shared_mlp/tests -v

MPLCONFIGDIR=/tmp/stints_shared_mlp_mpl .venv/bin/python \
  -m experiments.stints_shared_mlp.run
```

The matrix runner preserves completed runs when resumed with the same
configuration. It refuses incompatible output roots and partial individual
run directories. `--no-test` keeps the matrix dev-only. To train one objective:

```bash
.venv/bin/python -m experiments.stints_shared_mlp.train \
  --loss negative_binomial \
  --output-dir experiments/stints_shared_mlp/outputs/custom_nb
```

Each run writes `best.keras`, matching `objective.json` and
`objective_weights.npz`, configuration/provenance hashes, training-only
vocabulary and normalization, history, point predictions, and metrics. Metrics
include home/away/difference MSE, RMSE, MAE, signed bias, and duration buckets
`≤15`, `15–30`, `30–60`, `60–120`, `120–300`, and `>300` seconds. A constant
scoring-rate baseline is fitted on train only. The matrix report includes
comparison tables and learning curves.

To regenerate the comparison or evaluate an already-frozen checkpoint:

```bash
MPLCONFIGDIR=/tmp/stints_shared_mlp_mpl .venv/bin/python \
  -m experiments.stints_shared_mlp.report \
  --run-root experiments/stints_shared_mlp/outputs/loss_comparison_seed42

.venv/bin/python -m experiments.stints_shared_mlp.train \
  --output-dir experiments/stints_shared_mlp/outputs/custom_nb --evaluate test
```

## Follow-up: exclude stints shorter than 60 seconds

The duration-filtered comparison keeps **stints lasting at least 60 seconds**
in train, dev, and test. It preserves parent split membership and relative order;
the shuffled data is not reshuffled. Normalization and the player vocabulary are
fitted on retained training rows only. Original datasets and runs stay available.

The retained cohort has **138,933 stints**, down from 232,656:

| Split policy | Train | Dev | Test |
|---|---:|---:|---:|
| Historical | 116,997 | 10,930 | 11,006 |
| Shuffled | 116,481 | 11,359 | 11,093 |

The per-partition counts differ because filtering preserves existing assignments.
Both policies retain the same complete set of stint identities. All model,
loss, minibatch, initialization-seed, and early-stopping settings remain those
of the first comparison. This remains a comparison of the three losses with
learned player embeddings, not an embedding ablation.

```bash
.venv/bin/python -m experiments.stints_shared_mlp.prepare \
  --data-dir project/data/processed/stints_6seasons_unfiltered_features_v2 \
  --output-dir project/data/processed/stints_6seasons_unfiltered_features_v2_min60 \
  --min-stint-seconds 60

.venv/bin/python -m experiments.stints_shared_mlp.prepare \
  --data-dir project/data/processed/stints_6seasons_shuffled_once_seed43 \
  --output-dir project/data/processed/stints_6seasons_shuffled_once_seed43_min60 \
  --min-stint-seconds 60

MPLCONFIGDIR=/tmp/stints_shared_mlp_mpl .venv/bin/python \
  -m experiments.stints_shared_mlp.run \
  --chronological-data project/data/processed/stints_6seasons_unfiltered_features_v2_min60 \
  --shuffled-data project/data/processed/stints_6seasons_shuffled_once_seed43_min60 \
  --output-dir experiments/stints_shared_mlp/outputs/loss_comparison_min60_seed42

.venv/bin/python -m experiments.stints_shared_mlp.compare_duration \
  --run-root experiments/stints_shared_mlp/outputs/loss_comparison_min60_seed42 \
  --reference-root experiments/stints_shared_mlp/outputs/loss_comparison_seed42 \
  --min-stint-seconds 60
```

`FILTER_COMPARISON.md` evaluates the original models and the retrained models on
the **same retained dev/test stint identities**. Comparing raw all-stint errors
to raw long-stint errors would confound the change in training with a change in
evaluation examples. The report also includes direction accuracy on non-tied
stints, with tie and non-tie counts reported explicitly. Test results are
descriptive; loss selection still uses dev joint MSE only.
