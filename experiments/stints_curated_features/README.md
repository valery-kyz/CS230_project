# Curated player features and additive baselines

This experiment builds nested **120-feature and 180-feature** player profiles
from the collected 507-feature table, then compares them with the original full
input. Feature selection uses only the chronological training partition's
previous-season player profiles. The same frozen column lists are used under
both random whole-game and chronological whole-game evaluation.

The goal is reliable, distinct basketball information: physical and movement
proxies, production and efficiency, shooting and spacing, creation and passing,
driving, screening and off-ball activity, rebounding, and defensive style.
Passing, screening, shooting and defensive traits can support hypotheses about
player complementarity. Individual season aggregates do not directly measure
pair synergy, and collecting more columns cannot guarantee useful interactions.
Height, weight, age, position and observed movement are the available physical
proxies; wingspan, vertical leap and strength measurements were not collected.

## Selection and quality checks

The selected lists, per-feature explanations and candidate rejection reasons
are written under `selection/`. Each selected feature is checked for observed
coverage, exposure where appropriate, raw variation and variation after the
training-only clipping/imputation policy. Repeated age/game metadata, aliases,
complementary encodings, nearly duplicate measurements and unreliable sparse
percentages are screened. Domain coverage prevents a univariate outcome ranking
from replacing useful style traits with many copies of scoring volume.

No dev or test outcomes rank individual features. The 120-feature list is nested
within the 180-feature list. The original 507 columns remain a diagnostic control.
The model count comparison, rather than the requested number alone, determines
whether the larger curated set is useful.

## Matched models

[Architecture diagrams for nonlinear additive and matchup MLP](ARCHITECTURE.md)
show the layer widths, shared weights, pooling and output calculation.

For the selected player features `x_i`, all additive models use

```text
logit = home_bias + mean(home player scores) - mean(away player scores)
```

- **Linear additive:** a shared player score `w @ x_i`. This model cannot express
  teammate or opponent interactions. Float64 LBFGS fits the regularized training
  BCE to convergence; L2 values 0.0001, 0.001, 0.01, 0.1 and 1 are selected by dev BCE.
- **Nonlinear additive:** shared player MLP `F → 64 ReLU → 32 ReLU → 1`, then
  the same additive team comparison. Nonlinear individual feature effects do not
  introduce nonlinear interactions between different players.
- **Matchup MLP:** the existing shared `F → 64 ReLU → 32 ReLU` encoder, five-player
  mean pooling, and symmetric shared matchup scorer. This model can express
  nonlinear lineup and opponent dependencies. A gain over the nonlinear additive
  control would be consistent with useful additional dependencies, not proof of
  causal lineup synergy.

The neural models retain batch size **1024**, Adam learning rate **0.001**, matrix
L2 **0.001**, zero bias penalty, maximum 100 epochs, patience 12 and minimum
improvement 0.0001. Fresh initialization seeds are 42, 43 and 44. There is no VQ
step: this checks the information entering the encoder before further compression.
Architecture sizes differ, and the fixed neural optimizer settings do not
establish the best possible performance of every model family.

## Cohort and evaluation

The source cohort is unchanged: **120,086 unfiltered stints / 3,930 games** from
2023–24 through 2025–26. Features use previous-season Regular Season profiles.
Missing prior-season players remain included with the source presence flag and
training-fitted imputation. The same existing game assignments, labels and
per-column preprocessing are preserved; selecting columns does not change the
cohort. Targets are home outcome credit: win=1, tie=0.5, loss=0. BCE includes ties;
accuracy is reported only on decisive stints.

Each of three feature counts, two split policies and three seeds gets all seven
candidate recipes: five linear penalties and two neural models, for **126 fits**.
All checkpoints and dev-only choices freeze before any new test evaluation.
Chronological results are primary; random whole-game results are a sensitivity
comparison and remain retrospective. Chronological seeds share one partition;
linear optimization is deterministic on that partition.

Feature count recommendation is predeclared: choose the smallest count within
**0.0001 mean dev BCE** of the best candidate under that split policy, then the
lowest dev BCE at that count. The strict dev minimum is recorded separately.
Test outcomes do not choose a count, penalty or model family. These are exploratory
comparisons on a previously studied source cohort, not an untouched external test.

## Run

Use the existing project environment from the repository root:

```bash
.venv/bin/python -m experiments.stints_curated_features.selection
.venv/bin/python -u -m experiments.stints_curated_features.run --workers 3
.venv/bin/python -m experiments.stints_curated_features.report
```

Training slices the frozen normalized 507-column parent profile matrices; it
does not alter the source data, preprocessing states or earlier model checkpoints.
The report and machine-readable results are written to
[outputs/feature_comparison/RESULTS.md](outputs/feature_comparison/RESULTS.md).

## Accuracy including ties

The original decisive-stint accuracy remains explicitly labeled; ties always
contribute to BCE training and evaluation. A separate
[all-stint three-way accuracy report](outputs/tie_aware_accuracy/RESULTS.md)
uses a tie band around the scalar outcome-credit score. Band widths are chosen
on dev data and frozen before computing the new test metrics. It reports tie
recall, tie precision, confusion matrices, macro recall and always-one-class
references. A score near 0.5 does not identify tie probability, so this is a
classification heuristic rather than a calibrated three-class output.

```bash
.venv/bin/python -m experiments.stints_curated_features.tie_aware
```
