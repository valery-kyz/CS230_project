# Does a randomly initialized scoring layer improve the co-play correction?

The demo predicts the home-win logit by adding a learned co-play correction
to a frozen ridge prediction. This experiment changes the initial weights of
the final `pair_score` layer in that correction. The original zero kernel
starts the model at the ridge prediction. The challenger uses Glorot uniform
weights for the same 32-by-1 kernel. Both start with zero scoring bias. The
standalone co-play model already uses Glorot initialization.

## Current demo setting (four threads)

With four TensorFlow intra-op threads on all three splits, zero initialization
averaged 73.11% test accuracy and 0.5099 test log loss. Glorot averaged
72.99% and 0.5142. Both averaged 73.83% validation accuracy. Zero gave two
more correct game predictions across
1,770 split-game appearances. [Paired four-thread results](four_thread_summary.json)

A second four-thread Glorot run trained from scratch on each split and
reproduced every epoch's recorded metrics and every validation and test
prediction exactly.

| Random split | Zero test accuracy | Glorot test accuracy | Zero test log loss | Glorot test log loss |
| --- | ---: | ---: | ---: | ---: |
| 42 | 72.37% | 72.20% | 0.5255 | 0.5338 |
| 43 | 72.71% | 72.54% | 0.5174 | 0.5144 |
| 44 | 74.24% | 74.24% | 0.4868 | 0.4943 |

### Standalone ridge on the same games

We refit the demo's regular ridge on the same 10,267 training games for each
seed. It predicts point margin from the difference between the teams'
minute-weighted player profiles and converts that margin into a win probability.
Its scores matched the ridge component in both four-thread co-play checkpoints
on every validation and test game.

| Model | Training accuracy | Training log loss | Validation accuracy | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular ridge | 67.90% | 0.5989 | 68.21% | 68.87% | 0.5974 |
| Ridge + co-play, Glorot | 73.42% | 0.4979 | 73.83% | 72.99% | 0.5142 |
| Ridge + co-play, zero | 73.08% | 0.4996 | 73.83% | 73.11% | 0.5099 |

Training scores are in-sample predictions from the selected checkpoints with
dropout disabled and the full fitted ridge. During fitting, the hybrids
received out-of-fold ridge predictions for training games. Each split has
582 validation and 590 test games. Both hybrids beat ridge on accuracy and log
loss on all three test splits. Glorot gained 4.12 percentage points of test
accuracy (95% paired game-bootstrap interval +2.14 to +6.07), and zero gained
4.24 points (+2.41 to +6.07). [Per-split scores and paired intervals](ridge_comparison.json)

## Three-thread experiment

Glorot reached lower test log loss than the freshly trained zero control on
all three splits. Its mean test accuracy rose by 0.34 percentage points,
equivalent to six more correct predictions in 1,770 split-game appearances.
The archived demo retained the highest mean test accuracy and lowest mean
test log loss of the three.

| Random split | Fresh zero accuracy | Glorot accuracy | Archived demo accuracy | Fresh zero log loss | Glorot log loss | Archived demo log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 70.68% | 72.88% | 72.37% | 0.5431 | 0.5204 | 0.5255 |
| 43 | 71.19% | 71.19% | 72.71% | 0.5397 | 0.5358 | 0.5174 |
| 44 | 73.90% | 72.71% | 73.90% | 0.4980 | 0.4945 | 0.4980 |
| **Mean test** | **71.92%** | **72.26%** | **72.99%** | **0.5269** | **0.5169** | **0.5136** |

The paired 95% intervals for Glorot minus fresh zero were −1.14 to +1.81
percentage points for test accuracy and −0.0248 to +0.0040 for test log loss.
These 590-game test sets cover 1,521 distinct games. The fresh zero control
matched the archived demo's metrics on seed 44 and differed on seeds 42 and
43. The fresh pair provides the controlled initializer comparison, while the
archived checkpoints answer whether the change beat the selected project demo.

### Learning during training

| Mean validation metric across splits | Fresh zero | Glorot |
| --- | ---: | ---: |
| Log loss before training | 0.5935 | 0.6240 |
| Log loss after 5 epochs | 0.5724 | 0.5931 |
| Log loss at the selected checkpoint | 0.4955 | 0.4942 |
| Accuracy at the selected checkpoint | 74.46% | 73.54% |

The zero control reached lower validation log loss by epoch 5 in every
split. Glorot caught up later. The selected epochs for zero versus Glorot
were 64 versus 89 on seed 42, 26 versus 56 on seed 43, and 73 versus 47
on seed 44. [Paired metrics and intervals](summary.json)

## Comparison

Each initializer is trained from scratch on the three archived random demo
splits (seeds 42, 43 and 44). Each split has 10,267 training, 582 validation
and 590 test games. Both arms use the demo's prepared player profiles,
observed player minutes, teammate and opponent co-play matrices, out-of-fold
ridge predictions for training and the same frozen ridge for evaluation.

We build the original hybrid in both arms, then assign the challenger's
scoring kernel with a separate Glorot draw seeded by the split seed. This
keeps other initial weights and the dropout generators paired. The runner
compares a hash of the other initial model variables at each seed. Training
uses Adam at 0.001, batches of 64 and the demo's 150-epoch cap with early
stopping (patience 20, minimum improvement 0.0001). Each arm selects its
lowest validation log loss, including its own epoch-zero checkpoint.

## Why the original zero controls differed

Changing one runtime setting reproduced the discrepancy. With the same data,
initial weights, optimizer and seed, the seed-42 hybrid's first validation
loss after training was 0.5981580019 with three TensorFlow threads per CPU
operation and 0.6025485992 with four. Both runs started at 0.6037678123. The
four-thread value matched the archive exactly.

Across complete fits, four intra-op threads reproduced every archived
training and validation epoch and each held-out prediction for seeds 42 and
43. For seed 44, the three-thread run reproduced the archive exactly. The
archive logged a restart before the published seed-44 fit. It did not record
thread counts, so these are verified reproduction settings on this machine.

A separate seed-42 check held the minibatches and dropout state fixed. After
the first batch the weights were identical. On the second batch, changing
from three to four threads changed some hidden-layer gradients by up to
7.3 × 10⁻¹¹. After the optimizer update, 144 weights differed. Parallel
floating-point operations can group additions differently. Repeated weight
updates can amplify those small differences. [TensorFlow determinism guide](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism)

## Reproduce

Run from the repository root with the archived nine-season demo data present.
To reproduce the original three-thread initializer comparison, use the
following settings.

```sh
export PYTHONPATH=project_demo
export TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_score_initialization.run
.venv/bin/python -m experiments.whole_game_score_initialization.analyze \
  --results experiments/whole_game_score_initialization/outputs \
  --output experiments/whole_game_score_initialization/summary.json
```

For the four-thread demo comparison, keep the same inter-op and BLAS settings
and run both initializers on all three splits in a separate output directory.

```sh
export TF_NUM_INTRAOP_THREADS=4
results=experiments/whole_game_score_initialization/outputs/archive_replay
.venv/bin/python -m experiments.whole_game_score_initialization.run --results "$results"
.venv/bin/python -m experiments.whole_game_score_initialization.analyze --results "$results" \
  --output experiments/whole_game_score_initialization/four_thread_summary.json
```

Each run saves the fitted model, training history and game-level predictions
under `outputs/seed_<seed>/<initializer>/`. The analyzer pairs predictions by
game ID, verifies the shared ridge logits and calculates each split's accuracy
and log loss. It weights the three splits equally. Its 95% intervals use
4,000 paired bootstrap resamples clustered by game ID, so a game that occurs
in two test sets stays together. These intervals describe game sampling for
the fitted checkpoints.
