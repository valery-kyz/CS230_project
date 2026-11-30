# Nonlinear player encoder on the project demo benchmark

The incumbent uses a linear 507 → 32 player projection. The challenger uses 507 → 64 → ReLU → 32. Both use the same frozen ridge, four attention heads with eight channels each, and observed minutes and court overlap.

The demo randomly splits games from the three most recent seasons and adds the six older seasons to training. Each seed has 10,267 training, 582 validation and 590 test games. Opening profiles use the current season’s final profile for the corresponding phase when the previous regular-season profile is missing. Normalization uses the recent training games. The earlier capacity study randomly split all nine seasons, used 8,017 training games, and used strict prior-season profiles. Its 70.59% validation accuracy for the nonlinear encoder and 69.66% for its control describe that earlier protocol. [Capacity study](RESULTS.md)

| Partition | Demo accuracy | Demo log loss | Encoder accuracy | Encoder log loss | Accuracy change, pp [95% CI] | Log-loss change [95% CI] |
|:---|---:|---:|---:|---:|---:|---:|
| Validation | 73.94% | 0.4914 | 73.08% | 0.4985 | -0.86 [-2.30, +0.51] | +0.0071 [-0.0052, +0.0193] |
| Test | 72.99% | 0.5136 | 72.20% | 0.5210 | -0.79 [-2.16, +0.58] | +0.0073 [-0.0056, +0.0200] |

Each seed receives equal weight. Deltas are encoder minus demo. The 95% intervals use 4,000 paired bootstrap draws by unique game ID within each partition, sharing each game’s draw across seeds. They treat the fitted checkpoints as fixed.

Each model trained on its seed’s training games and selected its checkpoint by validation log loss. The test scores describe held-out games within each demo split. Of the 1,521 distinct demo test games, 581 also appeared in at least one of the earlier capacity study’s validation sets.

## Results by seed

| Partition | Seed | Demo accuracy | Demo log loss | Encoder accuracy | Encoder log loss |
|:---|---:|---:|---:|---:|---:|
| Validation | 42 | 71.31% | 0.5063 | 70.62% | 0.5225 |
| Validation | 43 | 75.26% | 0.4766 | 74.40% | 0.4830 |
| Validation | 44 | 75.26% | 0.4913 | 74.23% | 0.4900 |
| Test | 42 | 72.37% | 0.5255 | 71.53% | 0.5433 |
| Test | 43 | 72.71% | 0.5174 | 71.53% | 0.5149 |
| Test | 44 | 73.90% | 0.4980 | 73.56% | 0.5047 |
