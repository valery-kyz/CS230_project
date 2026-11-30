# LayerNorm before the teammate query and key projections

This experiment tests whether variation in the scale of the projected player
vectors contributes to near-one-hot teammate attention in the ridge hybrid.
For each player, it applies one shared trainable LayerNorm across the 32
embedding features before the query and key projections. It adds 32 gains and
32 biases. The values and residual connection use the original embedding.
The opponent block uses the original architecture.

Each teammate head still uses the scaled dot product plus the log of the
eligible pair's share of court time. A head can learn to amplify differences
after normalization. The archived checkpoint is the comparison for each seed.
Both fits use the same game split, frozen ridge and out-of-fold offsets, batch
size (64), Adam learning rate (0.001), and validation-based checkpoint selection.
Each split has 10,267 training games, 582 validation games and 590 test games.

## Results

The original hybrid achieved lower validation and test log loss on all three
splits. Normalizing the inputs to the teammate projections substantially
reduced the concentration of attention. [Per-seed measurements](summary.json)

| Metric | Original hybrid | Teammate pre-projection LayerNorm |
| --- | ---: | ---: |
| Mean validation log loss | 0.4914 | 0.5107 |
| Mean test log loss | 0.5136 | 0.5306 |
| Mean test accuracy | 72.99% | 71.07% |
| Median gap between the two highest teammate logits | 447.95 | 0.53 |
| Mean largest teammate weight | 99.84% | 46.12% |
| Rows assigning over 99% to one player | 98.96% | 1.19% |
| Player appearances receiving zero weight across all teammates and heads | 7,829 of 37,902 | 0 of 37,902 |

The last four rows use test games. Across 1,521 distinct test games and 1,770
paired predictions, normalization increased log loss by 0.0170 (paired 95%
bootstrap interval +0.0002 to +0.0352). The attention shift shows that the
input to the teammate score projections matters for concentration. Retraining
also changes the learned projections, so this comparison cannot attribute
the prediction difference to any one embedding feature or player pair.

In Minnesota's April 2, 2024 game against Houston (seed 42 test set), three
original heads gave Alexander-Walker 100% of Edwards's attention at inference
precision. With LayerNorm, the four weights on Alexander-Walker were 1.52%,
0.78%, 22.97%, and 3.41%. He was still the top choice in one head.
Head numbers are local to each fitted model.

## Reproduce

Run from the repository root. The intra-op settings below reproduced the
original checkpoint for each seed in the [runtime comparison](../whole_game_score_initialization/README.md#why-the-original-zero-controls-differed).

```sh
export PYTHONPATH=project_demo TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
TF_NUM_INTRAOP_THREADS=4 .venv/bin/python -m experiments.whole_game_teammate_pre_norm.run --seed 42
TF_NUM_INTRAOP_THREADS=4 .venv/bin/python -m experiments.whole_game_teammate_pre_norm.run --seed 43
TF_NUM_INTRAOP_THREADS=3 .venv/bin/python -m experiments.whole_game_teammate_pre_norm.run --seed 44
.venv/bin/python -m experiments.whole_game_teammate_pre_norm.analyze
```

The analyzer pairs predictions on game ID and verifies that the base ridge
logits match. It computes the gap between the two highest eligible teammate
scores after adding the overlap term and before softmax. Rows with fewer than
two eligible keys are excluded from the gap and peak-weight statistics.
Counts pool both teams and all four heads across seed splits. Test confidence
intervals resample game IDs, keeping repeated games together and holding the
fitted checkpoints fixed.

## Fresh seeds and overfitting check

Split seeds 45, 46 and 47 each reshuffle the recent three seasons, append the
older six seasons to training, and refit the preprocessing and ridge model.
Each architecture uses the same training seed as its split. Two additional
pairs reuse split 45 with training seeds 46 and 47. Within that comparison
the games, preprocessing, ridge offsets and ridge coefficients are fixed.
The training seed controls initialization, minibatch order and dropout. All
ten fits use four TensorFlow intra-op threads and the original training and
validation checkpoint rules.

Training log loss is recomputed with dropout disabled at the selected
checkpoint using out-of-fold ridge offsets. The report includes a separate
training loss for the 2,745 training games from the three seasons represented
in validation and test. The later-season check scores 286 games played from
October 20 through November 28, 2026, using actual rotations and 2025–26
regular-season player profiles. It applies each split's frozen preprocessor.
Players without a previous-season profile receive the model's usual missing
profile representation. Prior profiles cover 90.7% of official minutes.

| Mean log loss, fresh splits | Original | Pre-projection LayerNorm |
| --- | ---: | ---: |
| Training games from the same three seasons as the shuffled holdouts | 0.4747 | 0.4779 |
| Validation games | 0.4722 | 0.4872 |
| Shuffled test games | 0.5074 | 0.5341 |
| Later 2026–27 games | 0.5788 | 0.5817 |

The original won on test log loss on each fresh split. The paired difference
in favor of the original averaged 0.0267 (95% game-bootstrap interval 0.0133
to 0.0407) across 1,525 distinct test games. Its test loss exceeded its
recent-season training loss by 0.0327, compared with 0.0562 for LayerNorm.
On the later games the difference fell to 0.0029 (interval −0.0210 to +0.0274).
Test accuracy on the fresh splits averaged 72.71% and 70.51% respectively.
On the later games it averaged 65.73% and 66.32%.

With split 45 fixed, the original won on test log loss for two of the three
training seeds. Despite the same games, the original heads picked the same
top teammate on only 45.3–48.8% of test player–head rows across pairs of
seeds, after matching head identities on validation games. The normalized
models agreed on 25.6–30.3%. Sharp selection persisted in the original model
while the identity of the selected player varied. [Per-fit metrics and uncertainty intervals](replication.json)

Run the following from the repository root with the environment variables from
the earlier reproduction instructions and `TF_NUM_INTRAOP_THREADS=4`.

```sh
for seed in 45 46 47; do
  .venv/bin/python -m experiments.whole_game_teammate_pre_norm.replicate --split-seed "$seed" --training-seed "$seed"
done
for seed in 46 47; do
  .venv/bin/python -m experiments.whole_game_teammate_pre_norm.replicate --split-seed 45 --training-seed "$seed"
done
.venv/bin/python -m experiments.whole_game_teammate_pre_norm.replication_report
```

## Blending learned weights with shared time

For each teammate head, allocate a fixed fraction of its weight in proportion
to eligible shared court seconds and retain its learned distribution for the
rest. Apply the mixture after masked softmax and before reading the values.
Both distributions use the same mask. A player with 20% of a row's shared
time receives at least 2% of the row weight under a 10% mixture.

This validation-only probe used the three original checkpoints from the fresh
splits and varied the fraction at inference, with all model parameters frozen.

| Weight allocated by shared time | Mean largest teammate weight | Mean validation log loss | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 0% | 99.88% | 0.47222 | 74.28% |
| 5% | 95.46% | 0.47197 | 74.28% |
| 10% | 91.04% | 0.47201 | 74.11% |
| 20% | 82.20% | 0.47279 | 73.94% |

Each positive mixture gave every active player positive incoming weight in
the evaluated games. The average top weight covers active player–head rows
with at least two eligible keys. The small log-loss differences provide
little basis for claiming a predictive improvement.
[Per-seed validation results](blend_validation.json)

```sh
.venv/bin/python -m experiments.whole_game_teammate_pre_norm.blend_probe
```

## Retraining with 10% shared time

The ridge hybrid allocates 10% of each teammate head to shared time in every
training and inference pass. The other 90% comes from its original masked
softmax, which includes the log-overlap prior. Both parts are added before
attention dropout and value aggregation. The mixture has no trainable
parameters. The opponent block uses the original scoring rule.

For each of seeds 45, 46 and 47, both architectures start from the same
initialization and use the same shuffled games, frozen ridge, preprocessing,
optimizer, dropout settings and validation checkpoint rule. The separate
2026–27 comparison uses the same 286 games as the earlier seed experiment.

| Metric | Original | Retrained 90/10 blend |
| --- | ---: | ---: |
| Mean validation log loss | 0.4722 | 0.4821 |
| Mean shuffled test log loss | 0.5074 | 0.5147 |
| Mean shuffled test accuracy | 72.71% | 71.92% |
| Mean 2026–27 log loss | 0.5788 | 0.5869 |
| Mean 2026–27 accuracy | 65.73% | 65.97% |
| Average largest teammate weight on shuffled test games | 99.88% | 91.02% |
| Test rows giving over 99% to one player | 99.20% | 0% |
| Active player appearances receiving zero weight across all teammate heads | 9,236 of 37,898 | 0 of 37,898 |

The blend raised shuffled test log loss on seeds 45 and 46 and lowered it
on seed 47. Its average increase was 0.0073 (paired 95% game-bootstrap
interval −0.0026 to +0.0172). On the 286 later-season games, the increase
was 0.0081 (−0.0085 to +0.0243). Both intervals include zero.

Across 151,592 test player–head rows with at least two eligible keys, the
learned component of the blend still placed an average of 99.83% on its top
player. The fixed time allocation accounts for most of the spread in the
combined weights. Every eligible pair received its minimum time-based share.
[Per-seed checkpoints' metrics and paired intervals](blend_retrained.json)

```sh
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 45 46 47; do
  .venv/bin/python -m experiments.whole_game_teammate_pre_norm.replicate --split-seed "$seed" --training-seed "$seed" --arms original overlap_10pct
done
.venv/bin/python -m experiments.whole_game_teammate_pre_norm.blend_report
```

## Shared time applied to the frozen original checkpoints

This replay uses seeds 45–47, 1,525 distinct historical test games and 286 later games with observed rotations. Each original checkpoint reproduced its archived logits within 0.000001. The shared-time fraction changes the teammate weights used in prediction. Coverage counts active player appearances receiving at least 1% from a different player in at least one teammate head. The 1% threshold makes small incoming weights measurable and excludes self-attention.

| Shared-time rule | Historical coverage | Historical accuracy | Historical log loss | Later coverage | Later accuracy | Later log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 63.54% | 72.71% | 0.5074 | 63.48% | 65.73% | 0.5788 |
| 5% | 73.93% | 72.71% | 0.5084 | 73.24% | 65.97% | 0.5775 |
| 10% | 96.51% | 72.49% | 0.5096 | 96.17% | 65.97% | 0.5760 |
| 20% | 99.06% | 72.37% | 0.5118 | 98.90% | 66.08% | 0.5733 |
| 10% when winner picks agree | 96.22% | 72.71% | 0.5095 | 95.88% | 65.73% | 0.5762 |

The last row tests an exploratory two-pass rule. It uses the 10% pass, including its probabilities and attention, when both passes pick the same winner. On disagreement it uses the original pass. It selected the 10% pass on 1,754 of 1,770 historical predictions and 850 of 858 later predictions. The winner decision is identical by construction. The change in log loss depends on how each game's probability moves.

The fixed 5% blend reduced the historical mean largest player weight from 99.88% to 95.46%. Three correct picks became wrong and three wrong picks became correct. These panels have also been used to evaluate earlier variants. The paired bootstrap groups repeat appearances of a game across seeds. [Full measurements and intervals](frozen_holdout.json)

To reproduce with the same environment as above, run `.venv/bin/python -m experiments.whole_game_teammate_pre_norm.frozen_holdout`.

## The app checkpoint with a 5% blend

The local showcase snapshot uses seed 42, epoch 37. Its saved model matches the training archive byte for byte. Applying the 5% shared-time rule at inference gave these paired results. Each row counts distinct games. The training row scores the exported model with its full fitted ridge on its own training games. The validation set was used for checkpoint selection. The later games use observed rotations and previous-season profiles.

| Set | Games | Original accuracy | 5% accuracy | Original log loss | 5% log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, in sample | 10,267 | 72.49% | 72.61% | 0.5090 | 0.5084 |
| Validation | 582 | 71.31% | 71.31% | 0.5063 | 0.5059 |
| Historical test | 590 | 72.37% | 72.71% | 0.5255 | 0.5264 |
| Oct 20–Nov 28, 2026 | 286 | 67.48% | 67.13% | 0.5677 | 0.5671 |

The blend changed no validation picks, corrected two historical test picks, and changed one correct later-season pick to the wrong winner. The historical test share of player appearances receiving at least 1% from another player in any head rose from 58.97% to 70.61%. All three evaluation sets had paired 95% bootstrap intervals for the log-loss change spanning zero. [Measurements, intervals and historical test results by season](showcase_blend.json)

Run `.venv/bin/python -m experiments.whole_game_teammate_pre_norm.showcase_blend` with the same environment as above to reproduce the comparison.
