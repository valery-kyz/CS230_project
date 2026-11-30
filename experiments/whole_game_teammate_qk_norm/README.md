# Bounded teammate attention

The saved Keras models concentrated more than 99% of teammate attention on
one player in 97–99% of validation rows with multiple eligible teammates.
This experiment tests whether bounding the learned teammate scores improves
winner prediction and makes the recorded minutes more influential.

For each attention head, normalize the query and key to unit length before
computing the learned score. For an eligible pair, the logits are

$$
  s_{ij}=\sqrt{8}\,\hat q_i^\top \hat k_j
       + \log\left(\frac{t_{ij}}{\sum_{k \in E_i}t_{ik}}\right),
$$

where $t_{ij}$ is observed shared court time and $E_i$ contains the eligible
players for query $i$. The learned score is bounded between $-\sqrt{8}$ and
$\sqrt{8}$. The mask-only variant drops the log-time term while still using
positive overlap to determine teammate eligibility. Both variants retain the
sequential opponent block and its observed overlap term.

Train the standalone model and the ridge correction for both conditions. Use
the archived nine-season Keras inputs, opening player profiles with season-end
fallback, shuffled whole-game splits, and seeds 42–44. Reuse the archived
ridge checkpoint and reconstruct its out-of-fold training offsets. Adam uses
a learning rate of 0.001 and batches of 64. Select checkpoints by validation
win log loss and evaluate the paired test games.

Run these commands from the repository root.

```bash
EXP=experiments/whole_game_teammate_qk_norm/artifacts
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_teammate_qk_norm.run \
  --output-dir "$EXP" --teammate-time observed
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_teammate_qk_norm.run \
  --output-dir "$EXP" --teammate-time mask-only
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_teammate_qk_norm.analyze \
  --output-dir "$EXP"
```

Each condition has one directory per seed with loss curves, predictions,
checkpoints, and a comparison to the archived reference. The analyzer writes
`diagnostics.json` with matched test metrics and the validation effect of
assigning every eligible teammate pair the same duration within each saved
checkpoint.

## Results

The table averages the three seeds, with 590 matched test games per seed.

| Teammate scoring | Standalone accuracy | Standalone log loss | Ridge + attention accuracy | Ridge + attention log loss |
| --- | ---: | ---: | ---: | ---: |
| Original dot product | 72.82% | 0.5221 | 72.99% | 0.5136 |
| Normalized, with shared minutes | 71.64% | 0.5450 | 71.98% | 0.5303 |
| Normalized, mask only | 69.89% | 0.5439 | 72.94% | 0.5162 |

Ridge alone scored 68.87% accuracy and 0.5974 log loss. In validation, the
share of hybrid teammate rows giving one player more than 99% of the weight
fell from 99.0% to 0% with normalized scores and shared minutes. Assigning
equal durations to eligible teammate pairs moved the hybrid's predicted
probabilities by 4.52 percentage points on average, up from 0.02 points for
the original checkpoint. This measures sensitivity within an already trained
model. The separately retrained mask-only hybrid nearly matched the original
test results and had lower log loss than the normalized hybrid trained with
shared teammate minutes.

## One learned scale per teammate head

The ridge hybrid learns four positive multipliers on the cosine similarities.
Each starts at √8 and is parameterized as the exponential of a trainable log
scale. The observed log-time prior is added after scaling. Each model trained
on 10,267 games per seed, with 582 validation and 590 test games. Validation
log loss selected the checkpoint. A fixed-scale hybrid was also trained afresh
with the same settings and TensorFlow thread counts. Its mean test log loss
was 0.5395 in this run. The earlier archived fixed-scale fit above reached 0.5303.

| Ridge hybrid | Mean validation log loss | Mean test log loss | Test winner accuracy | Mean largest teammate weight on test |
| --- | ---: | ---: | ---: | ---: |
| Original showcase checkpoint family | 0.4914 | 0.5136 | 72.99% | 99.84% |
| Matched fixed scales | 0.5169 | 0.5395 | 71.86% | 39.05% |
| Learned head scales | 0.5107 | 0.5260 | 72.03% | 37.26% |

| Seed | Selected epoch | Scales for heads 1–4 | Fixed test log loss | Learned test log loss |
| --- | ---: | --- | ---: | ---: |
| 42 | 8 | 2.29, 2.56, 2.80, 2.60 | 0.5545 | 0.5366 |
| 43 | 9 | 2.70, 2.77, 2.23, 2.42 | 0.5505 | 0.5385 |
| 44 | 6 | 2.40, 2.77, 2.62, 2.66 | 0.5135 | 0.5029 |

Every active player in all three model variants distributed weight in each
of the four heads. Across the splits this covered 151,608 test player–head
rows. The original model assigned over 99% to the query player themselves in
8.17% of those rows. Only 2 of 37,902 player–game appearances did that in
all four heads.

Incoming weight tells a different story. In the original hybrid, 36.73% of
player–game appearances were never the top choice of any row or head on
their team, including their own row. 20.66% received exactly zero incoming
weight across all four heads at inference precision. With learned scales,
12.27% were never the top choice and every player received positive incoming
weight. Counts include repeat games across seed splits. Top choice uses the
largest unrounded weight, with ties resolved by roster order.

To check stability, we paired heads across two seeds by maximizing top-player
agreement on shared validation games. We kept that pairing when measuring
agreement on the games held out for both seeds, joining rows by game, side
and query player ID and comparing selected player IDs. For the learned-scale
model the rates were 32.48% on 78 games (42/43), 37.72% on 93 games (42/44)
and 35.47% on 89 games (43/44). Each seed changes both training examples and
initialization. These results limit the basketball interpretation of individual heads.

Run from the repository root with the existing reference data.

```bash
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 VECLIB_MAXIMUM_THREADS=1
EXP=experiments/whole_game_teammate_qk_norm/artifacts
.venv/bin/python -m experiments.whole_game_teammate_qk_norm.run --output-dir "$EXP" --hybrid-scales fixed
.venv/bin/python -m experiments.whole_game_teammate_qk_norm.run --output-dir "$EXP" --hybrid-scales learned
.venv/bin/python -m experiments.whole_game_teammate_qk_norm.analyze_scales --output-dir "$EXP"
```

The runs save checkpoints and validation/test predictions under
`fixed-scales/observed` and `learned-scales/observed`. The analyzer writes
per-seed metrics, attention diagnostics and head assignments to
`learned-scales/summary.json`.
