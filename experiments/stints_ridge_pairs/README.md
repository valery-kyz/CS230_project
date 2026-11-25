# Stint margin with ridge and player pairs

Compare a frozen ridge model with two learned corrections on the same chronological, whole-game splits. The default dataset contains six seasons and 507 normalized, same-season final statistics per player. The run uses realized stint duration, so the evaluation is retrospective.

## Models

| Model | Teammate pairs | Opponent pairs |
|---|---|---|
| Ridge | — | — |
| Ridge + equal-weight pairs | Average the 10 pairs on each team | Average the 25 pairs across teams |
| Ridge + opponent-pair attention | Average the 10 pairs on each team | Learn a weight for each of the 25 pairs |

Ridge predicts home-minus-away points per minute from the difference of the teams' mean feature vectors and an intercept. It fits squared duration-scaled errors and chooses its regularization on development loss. The neural models get training offsets from five game-grouped ridge folds. Each fold's penalty and fit both exclude the games that fold predicts. Development and test offsets use the ridge model fitted on all training games.

A shared MLP encodes each player as a 64-dimensional vector. Both pair models use the full outer product of the two player vectors, which supplies 4,096 feature products per pair. Four learned projections of the product feed a small scoring MLP. Teammate and opponent pairs use separate scorers. A teammate score averages both player orders. The teammate correction is the home team's average minus the away team's average. An opponent pair score is the home–away order score minus the away–home order score.

Attention uses the projected pair features and both teams' mean encodings to assign a softmax weight across the 25 opponent pairs. Its logits are symmetric under a home–away swap. Pooling computes a weighted sum of the signed opponent scores. Equal pooling assigns each pair weight 1/25.

### Duration

The prediction in points is `minutes × (ridge rate + teammate correction + opponent correction)`. Every included pair shares the stint duration. The loss applies Huber with delta 1.5 to the point-margin error divided by `sqrt(max(minutes, 1))`. The one-minute floor caps the division for short stints, while their shorter exposure limits how much the rate can change the predicted margin.

## Run

```sh
.venv/bin/python -m experiments.stints_ridge_pairs.run \
  --output-dir experiments/stints_ridge_pairs/outputs/chronological_seed42
```

Use a fresh output directory for each run. Defaults retain all positive durations, use batches of 2,024, and start both neural models from ridge. Pass `--min-stint-seconds 60` to keep stints lasting at least one minute in every split. The trained checkpoints are selected by development Huber loss. Test data are loaded after selection.

The output includes development and test predictions, model checkpoints, metrics by duration, a loss plot, and paired bootstrap intervals from resampling whole test games. Winner accuracy is the fraction of correct margin signs on non-tied stints.
