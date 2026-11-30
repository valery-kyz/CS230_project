# 2026–27 opening results with preseason profiles and date-aware fallback

The evaluation covers 286 regular-season games from 2026-10-20 through 2026-11-28. The completed 2025–26 regular-season profiles cover 90.70% of minutes. For the remaining 718 player-game appearances, the fallback starts from the latest available older profile or a training-fold newcomer average. It updates games played, minutes per game, and points per game using the player's box scores from strictly earlier dates that season. 120 fallback appearances had an older profile and 651 had earlier current-season games. Each training fold supplies its own population prior and each model uses its saved preprocessing. Rosters, minutes and court overlap come from the completed games.

Each table entry gives correct picks, accuracy and binary log loss. Each ensemble averages its original members’ home-win probabilities equally. All three saved season-end training folds and their matched game-date counterparts were evaluated, along with the newer game-date checkpoints.

## Most recent matched training splits

The first two columns share 9,478 training games through 2025-01-24 and a validation window ending 2025-03-13. The third column adds training games through 2026-01-22 for 10,790 training games, with validation through 2026-03-12.

| Model | Game-date training profiles | Season-end training profiles | Newer game-date fit |
| --- | ---: | ---: | ---: |
| Ridge | 181/286 (63.29%) / 0.6056 | 187/286 (65.38%) / 0.6200 | 179/286 (62.59%) / 0.6114 |
| Original, seed 42 | 187/286 (65.38%) / 0.5854 | 187/286 (65.38%) / 0.5799 | 185/286 (64.69%) / 0.5830 |
| Two seeds | 195/286 (68.18%) / 0.5688 | 188/286 (65.73%) / 0.5724 | 188/286 (65.73%) / 0.5661 |
| Five seeds | 190/286 (66.43%) / 0.5742 | 187/286 (65.38%) / 0.5637 | 192/286 (67.13%) / 0.5579 |
| Seed 142 | 190/286 (66.43%) / 0.5712 | 188/286 (65.73%) / 0.5879 | 189/286 (66.08%) / 0.6002 |
| Seed 242 | 189/286 (66.08%) / 0.5673 | 195/286 (68.18%) / 0.5646 | 192/286 (67.13%) / 0.5703 |
| Seed 342 | 176/286 (61.54%) / 0.6448 | 187/286 (65.38%) / 0.5886 | 184/286 (64.34%) / 0.5741 |
| Seed 442 | 190/286 (66.43%) / 0.5877 | 187/286 (65.38%) / 0.5893 | 184/286 (64.34%) / 0.5655 |
| Original, query/key L2 0.0001 | 191/286 (66.78%) / 0.5789 | 185/286 (64.69%) / 0.6228 | 189/286 (66.08%) / 0.5975 |
| Original, attention probability L2 0.01 | 193/286 (67.48%) / 0.5936 | 191/286 (66.78%) / 0.6160 | 189/286 (66.08%) / 0.5769 |
| Original, attention probability L2 0.05 | 189/286 (66.08%) / 0.6010 | 193/286 (67.48%) / 0.5864 | 183/286 (63.99%) / 0.6928 |
| Two-layer ReLU key | 192/286 (67.13%) / 0.5626 | 192/286 (67.13%) / 0.6140 | 184/286 (64.34%) / 0.5889 |
| Two-layer ReLU key, query/key L2 0.0001 | 190/286 (66.43%) / 0.5815 | 189/286 (66.08%) / 0.5599 | 179/286 (62.59%) / 0.6720 |
| Two-layer query + tanh | 195/286 (68.18%) / 0.5870 | 195/286 (68.18%) / 0.6224 | 197/286 (68.88%) / 0.5925 |
| Query + tanh, query/key L2 0.0001 | 186/286 (65.03%) / 0.5725 | 189/286 (66.08%) / 0.5850 | 189/286 (66.08%) / 0.6012 |
| Query + tanh, attention probability L2 0.05 | 194/286 (67.83%) / 0.5883 | 195/286 (68.18%) / 0.6075 | 191/286 (66.78%) / 0.6043 |
| Query + tanh, learning rate 0.0006 | 192/286 (67.13%) / 0.5867 | 187/286 (65.38%) / 0.5999 | 184/286 (64.34%) / 0.6300 |
| Query + tanh, learning rate 0.0003 | 193/286 (67.48%) / 0.6034 | 187/286 (65.38%) / 0.5829 | 184/286 (64.34%) / 0.6465 |
| Query + tanh, batch 32 | 193/286 (67.48%) / 0.6363 | 192/286 (67.13%) / 0.5797 | 191/286 (66.78%) / 0.5962 |
| Query + tanh, batch 128 | 189/286 (66.08%) / 0.5905 | 192/286 (67.13%) / 0.5810 | 188/286 (65.73%) / 0.6363 |
| Query + tanh, scorer dropout 0.10 | 184/286 (64.34%) / 0.6042 | 190/286 (66.43%) / 0.6078 | 190/286 (66.43%) / 0.6453 |

## Paired differences on the same 286 games

The first five rows compare training-profile timing with the training games held fixed. Intervals resample paired games and hold the trained models fixed.

| Comparison | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |
| --- | ---: | ---: |
| Season end minus game date, Ridge | +2.10 (-2.11, +6.29) | +0.0144 (-0.0098, +0.0387) |
| Season end minus game date, Original, seed 42 | +0.00 (-5.59, +5.59) | -0.0055 (-0.0514, +0.0387) |
| Season end minus game date, Two seeds | -2.45 (-7.69, +2.80) | +0.0036 (-0.0381, +0.0462) |
| Season end minus game date, Five seeds | -1.05 (-6.64, +4.55) | -0.0104 (-0.0477, +0.0290) |
| Season end minus game date, two-layer query + tanh | +0.00 (-4.90, +5.24) | +0.0354 (-0.0337, +0.1118) |
| Five seeds minus ridge, season-end training | +0.00 (-3.50, +3.50) | -0.0562 (-0.0885, -0.0199) |

## Accuracy with five-point near misses

Every correct winner counts. A wrong pick earns credit when the predicted home-minus-away margin is within 5 points of the final margin. Each model's positive margin multiplier is fitted on its earlier validation games. Ridge uses its margin prediction as the input to that calibration. Attention uses the win logit. An ensemble uses the logit of its average win probability. Each cell shows credited games, percentage, and additional games credited for near misses.

| Model | Game-date training profiles | Season-end training profiles | Newer game-date fit |
| --- | ---: | ---: | ---: |
| Ridge | 192/286 (67.13%, +11) | 195/286 (68.18%, +8) | 188/286 (65.73%, +9) |
| Original, seed 42 | 199/286 (69.58%, +12) | 196/286 (68.53%, +9) | 197/286 (68.88%, +12) |
| Two seeds | 208/286 (72.73%, +13) | 200/286 (69.93%, +12) | 203/286 (70.98%, +15) |
| Five seeds | 202/286 (70.63%, +12) | 199/286 (69.58%, +12) | 204/286 (71.33%, +12) |
| Seed 142 | 204/286 (71.33%, +14) | 202/286 (70.63%, +14) | 209/286 (73.08%, +20) |
| Seed 242 | 206/286 (72.03%, +17) | 204/286 (71.33%, +9) | 200/286 (69.93%, +8) |
| Seed 342 | 185/286 (64.69%, +9) | 201/286 (70.28%, +14) | 195/286 (68.18%, +11) |
| Seed 442 | 200/286 (69.93%, +10) | 202/286 (70.63%, +15) | 198/286 (69.23%, +14) |
| Original, query/key L2 0.0001 | 210/286 (73.43%, +19) | 193/286 (67.48%, +8) | 198/286 (69.23%, +9) |
| Original, attention probability L2 0.01 | 205/286 (71.68%, +12) | 203/286 (70.98%, +12) | 201/286 (70.28%, +12) |
| Original, attention probability L2 0.05 | 204/286 (71.33%, +15) | 201/286 (70.28%, +8) | 194/286 (67.83%, +11) |
| Two-layer ReLU key | 206/286 (72.03%, +14) | 199/286 (69.58%, +7) | 200/286 (69.93%, +16) |
| Two-layer ReLU key, query/key L2 0.0001 | 202/286 (70.63%, +12) | 200/286 (69.93%, +11) | 193/286 (67.48%, +14) |
| Two-layer query + tanh | 207/286 (72.38%, +12) | 208/286 (72.73%, +13) | 205/286 (71.68%, +8) |
| Query + tanh, query/key L2 0.0001 | 203/286 (70.98%, +17) | 198/286 (69.23%, +9) | 199/286 (69.58%, +10) |
| Query + tanh, attention probability L2 0.05 | 202/286 (70.63%, +8) | 204/286 (71.33%, +9) | 202/286 (70.63%, +11) |
| Query + tanh, learning rate 0.0006 | 203/286 (70.98%, +11) | 199/286 (69.58%, +12) | 199/286 (69.58%, +15) |
| Query + tanh, learning rate 0.0003 | 202/286 (70.63%, +9) | 197/286 (68.88%, +10) | 192/286 (67.13%, +8) |
| Query + tanh, batch 32 | 209/286 (73.08%, +16) | 201/286 (70.28%, +9) | 206/286 (72.03%, +15) |
| Query + tanh, batch 128 | 202/286 (70.63%, +13) | 203/286 (70.98%, +11) | 199/286 (69.58%, +11) |
| Query + tanh, scorer dropout 0.10 | 195/286 (68.18%, +11) | 203/286 (70.98%, +13) | 203/286 (70.98%, +13) |

## Earlier training fold for the 2023-24 opening

Training ended 2023-01-16 and validation ended 2023-03-08. All scores below use the same 2026–27 games.

| Model | As of game | Season end |
| --- | ---: | ---: |
| Ridge | 181/286 (63.29%) / 0.6116 | 185/286 (64.69%) / 0.6205 |
| Original, seed 42 | 180/286 (62.94%) / 0.6086 | 190/286 (66.43%) / 0.5978 |
| Two seeds | 188/286 (65.73%) / 0.6066 | 188/286 (65.73%) / 0.5882 |
| Five seeds | 190/286 (66.43%) / 0.6095 | 186/286 (65.03%) / 0.5794 |
| Seed 142 | 187/286 (65.38%) / 0.6255 | 189/286 (66.08%) / 0.5908 |
| Seed 242 | 178/286 (62.24%) / 0.6475 | 190/286 (66.43%) / 0.5805 |
| Seed 342 | 177/286 (61.89%) / 0.6219 | 186/286 (65.03%) / 0.6055 |
| Seed 442 | 179/286 (62.59%) / 0.6416 | 185/286 (64.69%) / 0.5994 |
| Original, query/key L2 0.0001 | 191/286 (66.78%) / 0.5918 | 189/286 (66.08%) / 0.6197 |
| Original, attention probability L2 0.01 | 190/286 (66.43%) / 0.5750 | 191/286 (66.78%) / 0.6130 |
| Original, attention probability L2 0.05 | 181/286 (63.29%) / 0.6076 | 201/286 (70.28%) / 0.6131 |
| Two-layer ReLU key | 182/286 (63.64%) / 0.5990 | 190/286 (66.43%) / 0.6016 |
| Two-layer ReLU key, query/key L2 0.0001 | 196/286 (68.53%) / 0.5932 | 188/286 (65.73%) / 0.5841 |
| Two-layer query + tanh | 186/286 (65.03%) / 0.5804 | 195/286 (68.18%) / 0.5909 |
| Query + tanh, query/key L2 0.0001 | 175/286 (61.19%) / 0.6215 | 182/286 (63.64%) / 0.6355 |
| Query + tanh, attention probability L2 0.05 | 185/286 (64.69%) / 0.5975 | 199/286 (69.58%) / 0.5575 |
| Query + tanh, learning rate 0.0006 | 187/286 (65.38%) / 0.5817 | 187/286 (65.38%) / 0.7917 |
| Query + tanh, learning rate 0.0003 | 177/286 (61.89%) / 0.6355 | 200/286 (69.93%) / 0.5986 |
| Query + tanh, batch 32 | 185/286 (64.69%) / 0.5963 | 184/286 (64.34%) / 0.6049 |
| Query + tanh, batch 128 | 173/286 (60.49%) / 0.6465 | 190/286 (66.43%) / 0.6479 |
| Query + tanh, scorer dropout 0.10 | 185/286 (64.69%) / 0.6020 | 195/286 (68.18%) / 0.5680 |

### Accuracy with five-point near misses

| Model | As of game | Season end |
| --- | ---: | ---: |
| Ridge | 189/286 (66.08%, +8) | 190/286 (66.43%, +5) |
| Original, seed 42 | 188/286 (65.73%, +8) | 198/286 (69.23%, +8) |
| Two seeds | 196/286 (68.53%, +8) | 198/286 (69.23%, +10) |
| Five seeds | 197/286 (68.88%, +7) | 195/286 (68.18%, +9) |
| Seed 142 | 199/286 (69.58%, +12) | 199/286 (69.58%, +10) |
| Seed 242 | 186/286 (65.03%, +8) | 201/286 (70.28%, +11) |
| Seed 342 | 192/286 (67.13%, +15) | 202/286 (70.63%, +16) |
| Seed 442 | 190/286 (66.43%, +11) | 192/286 (67.13%, +7) |
| Original, query/key L2 0.0001 | 203/286 (70.98%, +12) | 199/286 (69.58%, +10) |
| Original, attention probability L2 0.01 | 200/286 (69.93%, +10) | 206/286 (72.03%, +15) |
| Original, attention probability L2 0.05 | 191/286 (66.78%, +10) | 204/286 (71.33%, +3) |
| Two-layer ReLU key | 195/286 (68.18%, +13) | 202/286 (70.63%, +12) |
| Two-layer ReLU key, query/key L2 0.0001 | 206/286 (72.03%, +10) | 199/286 (69.58%, +11) |
| Two-layer query + tanh | 194/286 (67.83%, +8) | 204/286 (71.33%, +9) |
| Query + tanh, query/key L2 0.0001 | 187/286 (65.38%, +12) | 198/286 (69.23%, +16) |
| Query + tanh, attention probability L2 0.05 | 200/286 (69.93%, +15) | 208/286 (72.73%, +9) |
| Query + tanh, learning rate 0.0006 | 196/286 (68.53%, +9) | 197/286 (68.88%, +10) |
| Query + tanh, learning rate 0.0003 | 185/286 (64.69%, +8) | 208/286 (72.73%, +8) |
| Query + tanh, batch 32 | 195/286 (68.18%, +10) | 199/286 (69.58%, +15) |
| Query + tanh, batch 128 | 184/286 (64.34%, +11) | 199/286 (69.58%, +9) |
| Query + tanh, scorer dropout 0.10 | 189/286 (66.08%, +4) | 206/286 (72.03%, +11) |

## Earlier training fold for the 2024-25 opening

Training ended 2024-01-25 and validation ended 2024-03-14. All scores below use the same 2026–27 games.

| Model | As of game | Season end |
| --- | ---: | ---: |
| Ridge | 182/286 (63.64%) / 0.6090 | 188/286 (65.73%) / 0.6232 |
| Original, seed 42 | 184/286 (64.34%) / 0.6124 | 189/286 (66.08%) / 0.5948 |
| Two seeds | 184/286 (64.34%) / 0.6078 | 186/286 (65.03%) / 0.5935 |
| Five seeds | 190/286 (66.43%) / 0.5810 | 189/286 (66.08%) / 0.5839 |
| Seed 142 | 181/286 (63.29%) / 0.6158 | 184/286 (64.34%) / 0.6074 |
| Seed 242 | 178/286 (62.24%) / 0.6195 | 189/286 (66.08%) / 0.5786 |
| Seed 342 | 196/286 (68.53%) / 0.5568 | 183/286 (63.99%) / 0.6021 |
| Seed 442 | 180/286 (62.94%) / 0.5801 | 187/286 (65.38%) / 0.5910 |
| Original, query/key L2 0.0001 | 179/286 (62.59%) / 0.5931 | 192/286 (67.13%) / 0.6102 |
| Original, attention probability L2 0.01 | 186/286 (65.03%) / 0.6178 | 185/286 (64.69%) / 0.6064 |
| Original, attention probability L2 0.05 | 185/286 (64.69%) / 0.5774 | 187/286 (65.38%) / 0.5912 |
| Two-layer ReLU key | 192/286 (67.13%) / 0.6020 | 180/286 (62.94%) / 0.5971 |
| Two-layer ReLU key, query/key L2 0.0001 | 181/286 (63.29%) / 0.5752 | 189/286 (66.08%) / 0.5798 |
| Two-layer query + tanh | 191/286 (66.78%) / 0.6223 | 194/286 (67.83%) / 0.6285 |
| Query + tanh, query/key L2 0.0001 | 191/286 (66.78%) / 0.5802 | 190/286 (66.43%) / 0.5812 |
| Query + tanh, attention probability L2 0.05 | 186/286 (65.03%) / 0.6258 | 193/286 (67.48%) / 0.5844 |
| Query + tanh, learning rate 0.0006 | 189/286 (66.08%) / 0.5978 | 198/286 (69.23%) / 0.5663 |
| Query + tanh, learning rate 0.0003 | 192/286 (67.13%) / 0.5931 | 188/286 (65.73%) / 0.5895 |
| Query + tanh, batch 32 | 193/286 (67.48%) / 0.5831 | 189/286 (66.08%) / 0.5835 |
| Query + tanh, batch 128 | 183/286 (63.99%) / 0.6236 | 189/286 (66.08%) / 0.5801 |
| Query + tanh, scorer dropout 0.10 | 184/286 (64.34%) / 0.5945 | 192/286 (67.13%) / 0.5842 |

### Accuracy with five-point near misses

| Model | As of game | Season end |
| --- | ---: | ---: |
| Ridge | 190/286 (66.43%, +8) | 195/286 (68.18%, +7) |
| Original, seed 42 | 190/286 (66.43%, +6) | 198/286 (69.23%, +9) |
| Two seeds | 192/286 (67.13%, +8) | 194/286 (67.83%, +8) |
| Five seeds | 199/286 (69.58%, +9) | 199/286 (69.58%, +10) |
| Seed 142 | 188/286 (65.73%, +7) | 195/286 (68.18%, +11) |
| Seed 242 | 190/286 (66.43%, +12) | 198/286 (69.23%, +9) |
| Seed 342 | 207/286 (72.38%, +11) | 196/286 (68.53%, +13) |
| Seed 442 | 194/286 (67.83%, +14) | 196/286 (68.53%, +9) |
| Original, query/key L2 0.0001 | 193/286 (67.48%, +14) | 208/286 (72.73%, +16) |
| Original, attention probability L2 0.01 | 196/286 (68.53%, +10) | 195/286 (68.18%, +10) |
| Original, attention probability L2 0.05 | 197/286 (68.88%, +12) | 198/286 (69.23%, +11) |
| Two-layer ReLU key | 202/286 (70.63%, +10) | 192/286 (67.13%, +12) |
| Two-layer ReLU key, query/key L2 0.0001 | 191/286 (66.78%, +10) | 198/286 (69.23%, +9) |
| Two-layer query + tanh | 196/286 (68.53%, +5) | 205/286 (71.68%, +11) |
| Query + tanh, query/key L2 0.0001 | 201/286 (70.28%, +10) | 199/286 (69.58%, +9) |
| Query + tanh, attention probability L2 0.05 | 196/286 (68.53%, +10) | 203/286 (70.98%, +10) |
| Query + tanh, learning rate 0.0006 | 197/286 (68.88%, +8) | 205/286 (71.68%, +7) |
| Query + tanh, learning rate 0.0003 | 202/286 (70.63%, +10) | 194/286 (67.83%, +6) |
| Query + tanh, batch 32 | 202/286 (70.63%, +9) | 198/286 (69.23%, +9) |
| Query + tanh, batch 128 | 193/286 (67.48%, +10) | 199/286 (69.58%, +10) |
| Query + tanh, scorer dropout 0.10 | 194/286 (67.83%, +10) | 200/286 (69.93%, +8) |

## Reproduction

Use the [saved chronological fits](OPENING_SEASON_END.md#reproduction) and run from the repository root.

```sh
export PYTHONPATH=project_demo:.
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.opening_preseason_report
```
