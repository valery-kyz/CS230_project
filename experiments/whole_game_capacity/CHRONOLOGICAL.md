# Chronological standalone attention evaluation

Both models trained on 10,134 games from 2017-10-17 through 2025-06-22. The 1,305 games from 2025-10-21 through 2026-06-13 supplied the validation win log loss for checkpoint selection. The selected epochs were 30 for seed 42 and 39 for seed 142. The ensemble takes the arithmetic mean of the two home-win probabilities.

The player inputs use previous-season regular-season profiles. Missing profiles use the model's missing-value representation. Only historical training data were used to fit preprocessing. Player minutes and shared court time come from the completed game, so these scores describe retrospective winner prediction.

| Model | 2025–26 validation correct | Accuracy | Log loss | 2026–27 correct | Accuracy | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 42 | 900 / 1,305 | 68.97% | 0.5678 | 180 / 286 | 62.94% | 0.5945 |
| Seed 142 | 923 / 1,305 | 70.73% | 0.5487 | 188 / 286 | 65.73% | 0.5830 |
| Two-model ensemble | 937 / 1,305 | 71.80% | 0.5454 | 184 / 286 | 64.34% | 0.5805 |

The 2026–27 regular-season panel runs from 2026-10-20 through 2026-11-28. The ensemble accuracy has a 95% Wilson interval of 58.6% to 69.7% under an independent-game approximation. Always picking the home team gave 148 correct in 286 games (51.75%). Prior-season profiles cover 90.7% of test player minutes.

Earlier experiments in this project also scored this 2026–27 panel. This training run used it only for final evaluation. Both ensemble members scored each game once. [Machine-readable measurements](chronological.json) · [Individual 2026–27 game predictions](artifacts/chronological_2026_27/predictions-test.parquet)

## Reproduce

Run from the repository root with the historical data and the 2026–27 snapshot.

```sh
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.chronological_data
.venv/bin/python -m experiments.whole_game_capacity.chronological_fit --seed 42
.venv/bin/python -m experiments.whole_game_capacity.chronological_fit --seed 142
.venv/bin/python -m experiments.whole_game_capacity.chronological_fit --export
.venv/bin/python -m experiments.whole_game_capacity.chronological_report
```
