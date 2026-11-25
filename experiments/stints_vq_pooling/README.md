# Lineup-conditioned pooling over 32 player types

Each player keeps its assigned vector from the existing **32×32 VQ codebook**.
This experiment changes how the five vectors form a team summary. The weights
depend on the current five-player composition; no franchise ID is supplied.

For one team's five vectors `z_i ∈ R^32`, define:

```text
q = mean_i(z_i)                         # 32D lineup context
s_i = vᵀ tanh(W_p z_i + W_c q + b)      # one relevance score per player
alpha_i = exp(s_i) / sum_j exp(s_j)      # five positive weights, summing to 1
u = sum_i alpha_i z_i                   # 32D pooled team representation
```

`W_p` and `W_c` each have shape 16×32; `b` and `v` are 16D. The implementation
concatenates the player/context vectors and uses **64→16 tanh→1**, adding 1,056
pooling parameters. This network is shared across every player, lineup, and
home/away side. The nonlinearity lets context affect relative scores; a purely
additive linear context term would cancel in softmax.

The same player type can receive different weights in different lineups. Two
players of the same type in the same lineup receive equal per-player weights;
their repeated presence is retained. Reordering players reorders their weights
and leaves the pooled team representation unchanged.

`v` starts at zero, giving exactly **alpha_i=1/5**. The implementation expresses
weighted pooling as `mean + sum_i (alpha_i-1/5)*z_i`, so initial predictions match
the parent/mean control bit for bit while retaining attention gradients.

## What remains fixed

The player encoder and VQ codebook are frozen at each existing VQ32 checkpoint.
They keep the same 32 types, 32D vectors and profile assignments. The original
507 statistics remain the source inputs to that frozen encoder. No player-ID
residual, stint-duration input, starting context, opponent-conditioned pooling,
or team-identity embedding is introduced.

Each team still produces 32 features. The scorer still receives the 128D vector
`[u_H,u_A,u_H-u_A,u_H*u_A]` and its reversed version. Its shared
**128→64 ReLU→32 ReLU→1** head predicts expected outcome credit via sigmoid of
the forward-minus-reverse score plus a learned home bias.

Only pooling/head parameters train, using equal-stint BCE on win=1, tie=0.5,
loss=0. VQ dictionary/commitment losses and code reseeding are unnecessary while
the representation is frozen. These pooling weights describe model relevance,
not causal player contributions or minutes played.

## Matched comparison

Both variants start from the same frozen VQ32 parent checkpoint per seed:

- **Mean:** keep weights at 1/5 and fine-tune the matchup head.
- **Contextual:** learn the shared pooling weights and fine-tune the same head.

Both instantiate identical parameters and begin with identical full model
weights and predictions. The mean control's unused pooling module contributes
no predictions. Initialization seeds/source splits are 42/43/44: six fits total.
Adam learning rate 0.001, batch 256, matrix L2=0.001, maximum 100 epochs,
early-stopping patience 12/min_delta 0.0001. Epoch zero is eligible; checkpoints
and recipe ranking use dev BCE. All six fits freeze before final test evaluation.

The original **120,086 unfiltered stints** and source preprocessing are reused.
The frozen pre-pooling combinations remain **104,112 / 104,146 / 104,657** for
seeds 42/43/44. This study does not substitute the later ≥60-second cohort or
change those counts through a new codebook.

The experiment remains retrospective: same-season final player statistics and
random stint splits may share games across partitions. The test cohort was
already used in earlier exploratory studies. Attention diagnostics use dev only.

[Results](outputs/lineup_composition/RESULTS.md) ·
[Machine-readable summary](outputs/lineup_composition/summary.json) ·
[Grouped metrics](outputs/lineup_composition/comparison.csv)

The first six fits completed. Mean test BCE/decisive accuracy was
**0.688720 / 55.08%** for the mean control and **0.688705 / 55.10%** for contextual
pooling. These tiny descriptive differences do not establish an improvement.
Selected contextual checkpoints retained uniform weights to float32 precision;
the learned pooling matrices shrank close to zero under this training recipe.
This pilot therefore did not learn useful lineup-specific reweighting, and does
not establish that lineup interactions are absent. The 32 player types and all
pre-pooling combination counts remained unchanged. Five model/integration tests
passed, including context dependence, permutation invariance, and frozen profiles.

## Reproduce

```bash
MPLCONFIGDIR=/tmp/stints_vq_pooling_mpl .venv/bin/python -m experiments.stints_vq_pooling.run
MPLCONFIGDIR=/tmp/stints_vq_pooling_mpl .venv/bin/python -m unittest discover -s experiments/stints_vq_pooling/tests -v
```

Use a fresh `--output-dir` to retrain; completed fits are verified and reused.
`--sequential` uses one worker, and `--no-test` defers final evaluation.
