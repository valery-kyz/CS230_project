# NBA-team-specific pooling of 32 frozen player types

This experiment gives each NBA franchise its own **32 trainable type preferences**,
while retaining a shared lineup-composition interaction table. The player encoder
and **32×32 VQ codebook** stay fixed at the existing selected VQ32 checkpoints.
There are no individual-player ID residuals or new player types.

For team ID `T` and the five type assignments `t_i`:

```text
c[T,k] = count of type k in the five-player lineup / 5
s[T,i] = B[T,t_i] + sum_k A[t_i,k] * c[T,k]
alpha[T,i] = softmax_i(s[T,i])
u[T] = sum_i alpha[T,i] * codebook[t_i]    # 32D team vector
```

`A` is a shared **32×32** interaction table. `B` has **30×32 known-team
parameters**, plus a masked zero-effect unknown-team row. The same franchise
uses its row at home and away and across seasons. Different franchises can
weight the same type composition differently. A single scalar team bias would
cancel in softmax, so the preference is indexed by both team and player type.

Both tables start at zero, matching equal 1/5 pooling exactly. They receive
direct BCE gradients at initialization, avoiding the earlier attention MLP's
zero-output hidden-layer gate. Head-matrix L2 stays 0.001; **pooling L2 is zero**
in this first direct-table experiment, avoiding the prior branch's rapid shrinkage.
No entropy objective forces unequal weights: held-out BCE determines whether
the learned reweighting is useful.

The scorer remains shared and reads the 128D matchup vector
`[u_H,u_A,u_H-u_A,u_H*u_A]` and its reverse. Player ordering within teams is
irrelevant; duplicate types get equal per-player weights and retain multiplicity.
Unknown NBA team IDs contribute no team-specific bias.

## Matched experiment

The nine fits compare three recipes over seeds **42, 43, 44**:

1. **Mean:** uniform pooling; fine-tune the matchup head.
2. **Composition:** train `A` and the head; ignore `B`.
3. **Team + composition:** train `A`, NBA-team table `B`, and the head.

All variants instantiate identical parameters and start from the same VQ32 parent
within each seed. Their full initial states match. The player encoder/codebook
are hash-checked throughout training and remain unchanged. Source inputs,
preprocessing, and the original **120,086 unfiltered stints** are retained.
This is the cohort used for the 110,278-input audit, not the later ≥60-second
six-season study.

NBA team IDs come from an identity-only source projection aligned by original
stint row index. Vocabularies are fitted on training membership only, and identity
hashes/vocabularies are frozen with each checkpoint. Adam uses learning rate
0.001, batch 256, at most 100 epochs, patience 12 and min_delta 0.0001. Epoch zero
is eligible. Checkpoints and comparisons use dev BCE. All nine checkpoints freeze
before final test evaluation. Targets are home outcome credit: win=1, tie=0.5,
loss=0; accuracy covers decisive stints only.

## Results

Means across three fitted seeds:

| Pooling | Dev BCE | Test BCE | Decisive test accuracy |
| --- | ---: | ---: | ---: |
| Mean | 0.688105 | 0.688720 | 55.08% |
| Composition | 0.688105 | 0.688715 | 55.13% |
| Team + composition | 0.688122 | 0.688718 | 55.17% |

Unlike the previous MLP attention branch, the direct tables do update. Selected
composition models have mean `A` norm 1.362. The team model has mean selected
`A/B` norms 0.577/0.475, but its selected epochs are **0, 3, 0**: only seed 43
retains nonuniform team-specific pooling. Every training run updates the tables;
dev selection can still favor the initial equal-weight model.

These tiny score differences do not establish a predictive improvement. Mean
and composition-only dev losses differ by approximately 1.3e-9 and are effectively
tied; team-specific preferences have worse dev BCE under this fixed recipe.

The 32-type pre-pooling combinations stay **104,112 / 104,146 / 104,657** by seed.
Those describe prototype-only inputs; the team-conditioned model also receives
NBA team identities, so those counts do not enumerate its complete input state.

The random stint splits can share games and use retrospective season-final
player statistics. The holdout was already used in earlier exploratory studies.
Pooling weights measure predictive model relevance, not causal player impact.

[Full results](outputs/team_type_composition/RESULTS.md) ·
[Machine-readable summary](outputs/team_type_composition/summary.json) ·
[Grouped metrics](outputs/team_type_composition/comparison.csv)

[Team-specific train/dev loss curves](outputs/team_type_composition/loss_team_specific.png) ·
[All three pooling variants](outputs/team_type_composition/loss_all_pooling.png)

Each run saves `type_interactions.npy`, `team_type_bias.npy`,
`team_vocabulary.json`, the checkpoint, training history, and dev-only attention
diagnostics, including weights grouped by NBA team and player type.

## Reproduce

```bash
MPLCONFIGDIR=/tmp/stints_team_type_pooling_mpl .venv/bin/python -m experiments.stints_team_type_pooling.run
MPLCONFIGDIR=/tmp/stints_team_type_pooling_mpl .venv/bin/python -m experiments.stints_team_type_pooling.plot
MPLCONFIGDIR=/tmp/stints_team_type_pooling_mpl .venv/bin/python -m unittest discover -s experiments/stints_team_type_pooling/tests -v
```

Completed fits are checked and reused. Use a fresh `--output-dir` to retrain.
`--sequential` uses one fitting worker; `--no-test` defers final evaluation.
