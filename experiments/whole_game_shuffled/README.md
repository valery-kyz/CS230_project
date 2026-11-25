# Whole-game models with shuffled game assignments

For the separate window-start forecasting experiment using all stints, see
[five-minute sliding windows](../stints_five_minute_windows/README.md).
The corrected merged-window representation using every actual 5-vs-5 matchup is
documented in [five-minute lineups](../stints_five_minute_lineups/README.md).

This separate diagnostic experiment compares the existing whole-game models after changing the train/dev/test assignments from chronological partitions to random whole-game partitions. Existing source datasets, checkpoints and chronological reports remain unchanged.

Seeds **42, 43 and 44** each produce a different collection of **2,743 training / 582 dev / 589 test games** from the same 3,914 retained games. Whole games remain intact. All 507 player features, actual individual minute shares and observed teammate/opponent overlap matrices keep their row and player alignment.

Preprocessing is rebuilt from raw cleaned player-season profiles for each split. The original whole-game **0.5th/99.5th percentile clipping, imputation and normalization** are fitted on unique profiles appearing in training games only, then reused for dev/test. This experiment changes the game assignments, not the clipping policy.

The comparison includes:

- **Linear ridge:** additive on predicted point margin, using minute-weighted home-minus-away features, penalty 0.1 and an unpenalized intercept. Winners are predicted from the margin sign; no probability calibration is added.
- **Linear logistic:** additive on the home-win logit, using the training-only objective `BCE + 0.5 × 0.001 × sum(coefficients²)` with an unpenalized bias. Optimization uses full-batch float64 L-BFGS, at most 500 iterations, and a checked maximum absolute objective gradient of at most 1e-5.
- **Pooled MLP:** the saved 507→32→8 player encoder and shared nonlinear team-comparison head.
- **Self/cross-attention with individual minutes:** the existing attention backbone without observed pair-overlap priors.
- **Set attention with fixed minute pooling:** teammate attention followed by the exact individual-minute-weighted readout.
- **Self/cross-attention with observed overlap:** the existing backbone using measured teammate/opponent co-play.

Neural training retains Adam at 0.001, batch size 64, dropout 0.25, attention dropout 0.1, at most 150 epochs, patience 20 and min_delta 0.0001. The lowest dev BCE selects the checkpoint. Every selected fit is locked before test inference. Matching split and model initialization seeds mean reported variability combines partition and initialization changes.

Run from the repository root with the existing virtual environment:

```bash
.venv/bin/python -m experiments.whole_game_shuffled.run
```

The runner prepares new data and produces a saved comparison under this experiment's `outputs/` directory. Use a fresh output directory when starting another independent experiment. To regenerate the report and comparison plot from the final saved summary without fitting or evaluating models:

```bash
.venv/bin/python -m experiments.whole_game_shuffled.report --output-dir experiments/whole_game_shuffled/outputs
```

The main artifacts are `RESULTS.md`, `comparison.csv`, `comparison.png` and `summary.json`, plus per-run configuration, histories, selected weights and predictions. The report places the new results alongside the corresponding saved chronological scores. It also compares each strategy's dev/test home-win fraction, fraction of games decided by at most five points, and mean absolute final margin. These descriptive statistics use saved targets, without fitting or inference. Test membership and outcome mix differ between strategies, so the chronological/random table is not a paired comparison on identical test examples and its accuracy changes do not isolate split generalization.

These remain retrospective results: profiles are final same-season aggregates and minutes/overlap are observed during the analyzed game. Random assignments mix dates and often share player-season profiles across partitions. They answer a different generalization question from a chronological evaluation and do not establish pregame forecasting or causal player synergy.

Preprocessing statistics use only profiles appearing in training games; profiles can appear in both train and held-out games.

## Six-season extension

The separate six-season run uses the already collected **2020–21 through
2025–26** data. It retains 7,696 complete games from 7,737 discovered games;
41 games fail the existing box-score/clock/roster checks and are listed in
`data_6seasons/six_season_coverage.json`. Each of seeds 42, 43 and 44 has
**5,393 train / 1,144 dev / 1,159 test games**, preserving the original split
proportions. Whole games stay together.

All six models and their training settings remain the same. This whole-game
extension keeps all 507 features, phase-specific season-final player profiles,
actual minutes and observed co-play. Every positive-duration source stint is
used to reconstruct co-play, including short stints and garbage time. The
452-feature selection and 120-second cutoff from the stint experiment are
separate.

```bash
.venv/bin/python -m experiments.whole_game_shuffled.run_six_seasons
```

The runner prepares `data_6seasons/` if needed and writes to
`outputs_6seasons/`, preserving the original data and results. Use a fresh
`--output-dir` for a new fit. The same source/input fingerprint checks and
freeze-before-test policy apply. Completed fits may be resumed using
`--resume`; an incomplete fit directory must use a fresh output destination.

To prepare data without fitting, or regenerate the completed report:

```bash
.venv/bin/python -m experiments.whole_game_shuffled.prepare_six_seasons
.venv/bin/python -m experiments.whole_game_shuffled.report_six_seasons
```

Preparation uses canonical PBP final scores where older box-score metadata
does not contain them, validates those scores against summed player points,
and excludes zero-minute DNP roster rows. Finite conflicting scores are
quarantined. Player-minute and full-clock co-play validation stays unchanged.
The six-season profiles use the audited `profiles_v2` source-unit corrections.
The original three-season results used legacy descriptors, so the comparison
reflects both an expanded cohort and corrected cleaning, with different test
games. It does not isolate the effect of adding seasons.

`outputs_6seasons/RESULTS.md`, `comparison.csv`, `comparison.png`, and
`learning_curves.png` summarize the measured runs. The independent input audit
is recorded in `independent_audit_6seasons/verification.json`.
