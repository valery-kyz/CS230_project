# Stint MLP with learned player profiles

This experiment replaces each continuous player representation with exactly one
of **K shared, trainable 32D vectors**, before team pooling. The original study
uses K=32; the follow-up uses K=24. The input remains
the fixed **507 player statistics**; no player-ID lookup or individual identity
residual is supplied to the scorer.

```text
507 player statistics → shared 64 ReLU → 32 ReLU
                    → nearest learned profile among K
                    → mean of five profile vectors per team
                    → shared matchup scorer → outcome credit
```

For player state `h`, the forward representation is the exact codebook row
`c[argmin_k ||h-c[k]||²]`. A straight-through estimator carries the outcome
gradient to the encoder. The dictionary objective trains the codebook, and a
commitment term encourages the encoder to remain near its selected profile:

```text
loss = mean BCE(outcome credit, prediction)
     + mean ||codebook_vector − stop_gradient(encoder_state)||²
     + 0.25 × mean ||encoder_state − stop_gradient(codebook_vector)||²
```

The equal-stint BCE target is **win=1, tie=0.5, loss=0**. Output therefore
represents expected home outcome credit, including half-credit for ties.
The loss is not a literal three-class likelihood. Encoder/scorer matrices retain
Adam L2=0.001; codebook rows use the dictionary objective without L2.

## Initialization and training

Each seed initializes the encoder, comparison head, and home bias from the
previously frozen **dev-selected fixed-statistics MLP**, configuration `config_02`.
K-means initializes the K profile vectors from encoder states of **only the
player profiles present in training stints**. The encoder, scorer, and codebook
then train jointly. Unused codes are reseeded using training states only, with
the corresponding Adam moments reset. This maintains K occupied training codes;
it does not use held-out profiles or labels to populate them.

Seeds **42, 43, 44** reuse their original source splits and training-only
preprocessing. These seeds change the split and initialization together. The
study retains all **120,086 unfiltered stints**, matching the earlier
**110,278 distinct-input** audit. It does not substitute the later six-season
≥60-second cohort. Adam uses learning rate 0.001, batch 256, at most 100
fine-tuning epochs, patience 12, min_delta 0.0001, and dropout zero.

Epoch zero is eligible. Each checkpoint minimizes dev BCE, so a warm-started
quantized initialization can remain selected if fine-tuning does not improve it.
All three selected checkpoints and their baseline sources are hash-locked before
test evaluation. This is a warm-start/quantization/fine-tuning recipe comparison,
rather than an isolated causal comparison of quantization alone.

## What counts as a distinct stint combination

The count happens **before pooling**. Keep all five prototype vectors on the
home side and all five on the away side; ignore player order within each team,
preserve multiplicity, and preserve home/away orientation. For example, three
players sharing prototype 7 contribute three entries, not one.

The primary count uses exact equality of the actual codebook vectors. Separate
prototype-ID counts reveal any duplicated codebook rows. These are counts of
representations; aggregation does not create independent observations or prove
that grouped players have equal basketball ability.

The audit reads profile membership and split/source row IDs without loading
outcome arrays. It executes the player encoder and hard assignment, never team
pooling or the prediction head. `combinations.json` reports all/per-split counts,
the reduction from original inputs, code occupancy, profile/appearance frequencies,
and held-out combination overlap with training.

The same test cohort has been used in earlier exploratory studies; same-season
final player statistics make this retrospective analysis. Stint partitions can
share games. Performance does not establish future-game forecasting quality.

## Original 32-profile counts and performance

All three selected models use **32 distinct profile vectors**, including all 32
in their training stints. Distinct combinations are counted before pooling:

| Seed | Original distinct stint inputs | After 32-profile quantization | Reduction |
| --- | ---: | ---: | ---: |
| 42 | 110,278 | **104,112** | 5.59% |
| 43 | 110,278 | **104,146** | 5.56% |
| 44 | 110,278 | **104,657** | 5.10% |

Thus the 2,386 source player profiles become exactly 32 shared representations,
while five-versus-five prototype combinations remain numerous. Quantization
increases the fraction of held-out stint combinations previously seen in train
from roughly 11% in the original audit to roughly 18%.

Mean decisive test accuracy is **55.16%**, compared with **55.03%** for the source
continuous model. Test BCE is **0.688712**, compared with **0.688692**. These tiny
descriptive differences do not establish a predictive improvement. Seeds 42/44
select fine-tuning epoch 6; seed 43 retains its epoch-zero quantized initialization.

Each selected run exports `codebook.npy` (32×32 learned latent features) and
`profile_assignments.npy` (one code ID per prepared player-profile row), alongside
the checkpoint and count audit. Code IDs are local to each fitted seed.

[Full results and counts](outputs/vq32/RESULTS.md) ·
[Machine-readable summary](outputs/vq32/summary.json) ·
[Counts by seed](outputs/vq32/comparison.csv)

## Follow-up with 24 profiles

The follow-up keeps each vector 32-dimensional and changes only the codebook
size and its initialization to **24 profiles**. It reuses the same parent MLPs,
source stints, preprocessing, seeds, losses, and optimizer settings.

| Seed | Distinct combinations with 32 profiles | With 24 profiles | Reduction from original 110,278 |
| --- | ---: | ---: | ---: |
| 42 | 104,112 | **102,565** | 6.99% |
| 43 | 104,146 | **100,783** | 8.61% |
| 44 | 104,657 | **99,942** | 9.37% |

All 24 codes are occupied and have distinct vectors. Mean decisive test accuracy
is **54.93%** (32 profiles: 55.16%), with BCE **0.688745** (32 profiles: 0.688712).
Mean dev BCE remains slightly better with 32 profiles: 0.688147 versus 0.688166.
These small descriptive differences do not establish a predictive improvement.
All three VQ24 fits retain their epoch-zero quantized initialization: subsequent
joint fine-tuning did not improve dev BCE. The encoder had already been trained
in the parent MLP, and K-means learned these selected codebooks from its training
player representations.

[24-profile results and comparison](outputs/vq24/RESULTS.md) ·
[24-profile summary](outputs/vq24/summary.json)

## Reproduce

```bash
MPLCONFIGDIR=/tmp/stints_vector_quantized_mpl .venv/bin/python -m experiments.stints_vector_quantized.run
MPLCONFIGDIR=/tmp/stints_vector_quantized_mpl .venv/bin/python -m experiments.stints_vector_quantized.run --num-prototypes 24
MPLCONFIGDIR=/tmp/stints_vector_quantized_mpl .venv/bin/python -m unittest discover -s experiments/stints_vector_quantized/tests -v
```

Use a fresh `--output-dir` to retrain. Completed fits are checked and reused.
The default outputs are `outputs/vq32` and `outputs/vq24`, respectively. Changing
the number of profiles keeps each profile's width at 32. Each study freezes all
three checkpoints before its final test evaluation; the 24-profile report also
compares against the original 32-profile study on identical source rows.
`--no-test` defers prediction evaluation but still produces label-free combination
counts after freezing all three fits. `--sequential` uses one fitting worker.
