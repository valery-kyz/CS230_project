# Five-minute sliding-window forecasts

For merged windows represented by **every actual on-court matchup**, see
[`stints_five_minute_lineups`](../stints_five_minute_lineups/README.md).
This directory preserves the separate starting-lineup-only forecasting experiment.

This experiment uses **all source stints** to predict the score change over the
next five game-clock minutes. A new window starts every minute: `[0,5]`,
`[1,6]`, ..., `[43,48]`. Every complete regulation game provides 44 examples.
Short stints, tied stints, tied window outcomes, and garbage time remain included.
No 60-second or 120-second duration filter is applied.

Whole games are shuffled **once**, using seed 42, into 70% training, 15% dev,
and 15% test. All windows belonging to a game inherit that assignment. Window
overlap is permitted within each partition; no game crosses partitions.
Windows may cross quarter boundaries. Overtime is excluded from forecast
horizons; its source intervals still participate in full-game integrity checks.
Incomplete or inconsistent source games are quarantined and listed in the
coverage report rather than having missing time or scores invented.

## Inputs and target

Each example contains the two **starting five-player lineups**, with 452 features
per player, plus starting home-minus-away score divided by 20 and elapsed
regulation minutes divided by 48. The 452 columns use the existing frozen
regular-season feature selection. Player order within a lineup has no meaning.

Player features come from the **previous season's Regular Season profile**.
The six-season raw collection therefore supplies five target seasons:
2021–22 through 2025–26; 2020–21 supplies the first prior-season profiles.
Missing prior profiles, including rookies, are retained with the presence flag
set to zero and training-fitted imputation. Clipping, imputation and normalization
are fitted only on unique profile keys used by training window starters.

Labels are the exact home-minus-away score change from cached play-by-play.
Scoring events at a starting clock are already included in starting context;
events at the ending clock are included in the forecast label: `(start,end]`.
At a substitution boundary, the lineup beginning at that clock is selected.
This is an offline timestamp convention using officially corrected historical
events, not a reconstruction of what a live feed displayed before corrections.

Actual future substitutions, minute shares, co-play, and ending scores are
**not model inputs**. The target includes whatever substitutions occur over the
next five minutes, so this task estimates a game-state forecast rather than
isolated performance of a fixed lineup. Since every horizon is five minutes,
point-rate MSE is margin MSE divided by 25; all examples have equal loss weight.

The shuffled game split evaluates unseen games from the same mixed seasons.
It is not a chronological future-season backtest. Adjacent windows share 80%
of their duration; confidence intervals resample entire games.

## Models

| CLI variant | Architecture | Parameters |
| --- | --- | ---: |
| `linear` | Shared linear player scores, starting context, home bias | 456 |
| `attention` | Original stint model: 452→64 ReLU→32 ReLU, self/cross attention, signed player sum | 48,196 |
| `linear_encoder` | Same attention with a single linear 452→32 input projection | 31,620 |
| `attention_residual` | Linear player scores plus a zero-gated original-attention correction | 48,649 |

All models retain the existing three-parameter score/clock correction and home
advantage. The `linear` arm has a linear player readout; the clock modulation of
that readout means its complete parameterization is not globally linear.
The original self/cross attention blocks use four heads, width 32, FFN width 64,
and dropout 0.1. Each team shares the same weights.

The completed seed-42 comparison is in
[RESULTS.md](outputs/seed_42/RESULTS.md). The lowest-dev-MSE model was
`linear_encoder`: test MSE 31.4611 versus 32.0684 for the training-mean baseline,
a 1.89% reduction, with prediction–outcome correlation 0.1444. Gains remain
small. These numbers describe this five-minute, prior-season-feature task and
are not directly comparable to the older raw-stint errors.

## Run

Run from the repository root using the existing virtual environment:

```bash
.venv/bin/python -m experiments.stints_five_minute_windows.prepare
.venv/bin/python -m experiments.stints_five_minute_windows.train --workers 3
```

Preparation reads local raw files and cached play-by-play, without downloading
data. It writes `data/seed_42/` and refuses to overwrite existing artifacts.
Player features are stored once in `profiles.npy`; window archives contain
integer player-profile indices. Training gathers each batch without duplicating
the full player-feature tensors for every overlapping window.

Training defaults: Adam at 0.001, batch size 256, maximum 40 epochs, early
stopping patience 8, and fit seed 42. After the game split, training windows are
shuffled once for mixed batches, then that order is preserved every epoch.
Every variant uses the same order. Checkpoints minimize dev MSE. All models and
train/dev artifacts are hashed and frozen before test inference; the test set
does not determine checkpoints or hyperparameters.

Smoke test all four variants on small train/dev subsets, without reading test
labels for model evaluation:

```bash
.venv/bin/python -m experiments.stints_five_minute_windows.train \
  --smoke --workers 2 \
  --output-dir experiments/stints_five_minute_windows/outputs/smoke
```

Use a fresh `--output-dir` for each run. Available overrides include `--variants`,
`--epochs`, `--patience`, `--batch-size`, `--learning-rate`, `--seed`, and
`--threads`. Dependencies are the same as the original Keras stint experiment.

Outputs include individual checkpoints, histories, predictions, metrics,
`summary.json`, `RESULTS.md`, learning curves, comparison and calibration plots.
Reports contain a training-mean baseline, raw margin and per-minute metrics,
prediction–outcome correlation, and paired game-bootstrap confidence intervals.

## Predict an upcoming five-minute interval

Supply the current lineups, current score and elapsed game-clock time. Each
lineup contains five distinct NBA player IDs; `home_ids` and `away_ids` below
are those lists. No future game record, rotations or minutes are required.

```python
from experiments.stints_five_minute_windows.predict import predict_window

result = predict_window(
    checkpoint="experiments/stints_five_minute_windows/outputs/seed_42/linear_encoder/best.keras",
    prepared_data_dir="experiments/stints_five_minute_windows/data/seed_42",
    raw_dir="project/data/raw_6seasons",
    season="2026-27",
    home_players=home_ids,
    away_players=away_ids,
    home_score=50,
    away_score=48,
    elapsed_minutes=24,
)
```

This example forecasts elapsed game-clock minutes 24–29. The function reads
2025–26 regular-season profiles and applies the saved training normalizer.
It returns expected **home-minus-away points over the next five minutes** and
the corresponding rate, not a win probability. Missing individual profiles
are imputed and flagged; a wholly unavailable prior season raises an error.
The equivalent command-line interface is documented by:

```bash
.venv/bin/python -m experiments.stints_five_minute_windows.predict --help
```

## Checks

```bash
.venv/bin/python -m unittest discover \
  -s experiments/stints_five_minute_windows/tests -p 'test_*.py' -v
```

Tests cover scoring and substitution boundaries, quarter crossings, inclusion of
short stints and tied labels, game-disjoint partitions, prior-season profile
lookup, train-only preprocessing, model symmetries, serialization, residual
gradients, and game-clustered metrics.

An independent full-data audit also replays all play-by-play boundary scores
and reconstructs training-only normalization without using the saved fitter:

```bash
.venv/bin/python -m experiments.stints_five_minute_windows.verify
```

Its completed report is
[verification.json](outputs/verification/verification.json). All 288,068 window
labels passed replay, and all 1,271,476 normalized feature values matched
bit-for-bit. Verification reads held-out labels for integrity only and never
reads model performance or changes a checkpoint.
