# Improving the six-season stint model

All full-stint comparisons use the same chronological game split. There are 195,081 training stints from 6,541 games, 18,882 development stints from 586 games, and 18,693 test stints from 591 games. Inputs use season-final player profiles and realized durations. The evaluation is retrospective.

## Full-stint results

| Model | Seed | Test Huber | Margin MAE | Winner accuracy |
|---|---:|---:|---:|---:|
| Player-profile ridge | — | 1.89918 | 2.37411 | 55.30% |
| Context-aware ridge | — | 1.89328 | 2.36866 | 56.10% |
| Context ridge + additive player types | 42 | 1.89335 | 2.36870 | 56.08% |
| Context ridge + additive player types | 43 | 1.89355 | 2.36894 | 56.14% |
| Context ridge + type-pair effects | 42 | 1.89336 | 2.36871 | 56.08% |
| Context ridge + type-pair effects | 43 | 1.89336 | 2.36872 | 56.09% |
| Context ridge + learned pair encoder | 42 | 1.89412 | 2.37039 | 56.06% |
| Context ridge + learned pair encoder | 43 | 1.89343 | 2.36926 | 56.12% |
| Context ridge + learned encoder with PCA bypass | 42 | 1.89362 | 2.37016 | 56.12% |
| Context ridge + learned encoder with PCA bypass | 43 | 1.89320 | 2.36860 | 56.08% |

Winner accuracy excludes tied stints. The Huber loss includes short and tied stints.

- **Game context.** Ridge includes the starting score margin, elapsed time, starter count, a fourth-quarter or overtime indicator, and two starting-margin interactions. Test winner accuracy increased by 0.80 percentage points. A whole-game paired bootstrap gives a 95% interval of +0.24 to +1.39 points. The paired test Huber difference was −0.00590, with a 95% interval of −0.00977 to −0.00207. [Context metrics](outputs/context_ridge/metrics.json)
- **Player types.** K-means fitted 32 types using training profiles. The interaction model includes additive type effects and centered teammate and opponent interactions. The type models had similar accuracy to context ridge and slightly higher error. The number of distinct lineups matched to opponent lineups fell from 212,488 to 193,675 when replacing player-season profiles with types and ignoring player order within teams. [Type metrics](outputs/player_types/metrics.json)
- **Encoder bypass.** The matched pair models use identical trainable layers. The bypass adds 64 fixed principal components fitted on training profiles and scaled to match the initial encoder output. These components capture 88.3% of training profile variance. Paired intervals for the bypass versus the learned encoder included zero in both runs. [Seed 42 results](outputs/encoder_skip/seed_42/RESULTS.md) · [Seed 43 results](outputs/encoder_skip/seed_43/RESULTS.md)

## Possession scoring

The reconstruction retains completed possessions when their offense, scoring, and lineup assignment can be verified against local play-by-play and prepared stint boundaries. It yielded 1,169,742 training possessions and 105,088 test possessions. The accepted test possessions cover 17,393 stints and account for 90.3% of their split's audited points.

| Scoring model | Test margin MAE | Test winner accuracy |
|---|---:|---:|
| Minutes + linear | 2.387 | 55.78% |
| Predicted possessions + linear | 2.383 | 55.03% |
| Predicted possessions + MLP | 2.382 | 55.41% |
| Observed possessions + linear | 2.242 | 66.71% |
| Observed possessions + MLP | 2.240 | 66.74% |

These metrics use **points from accepted possessions** for every row in the table. The observed counts are available after a stint. On stints where both sides have at least one observed possession, the linear models score 55.94% with minutes and 63.47% with observed counts. Fixed scoring rates multiplied by the observed counts reach 64.61% on the full accepted cohort. Most of the apparent lift comes from knowing the actual exposure. [Possession results](outputs/possession_models/seed_42/RESULTS.md) · [Test reconstruction coverage](outputs/possession_data/test_coverage.json)

The predicted-count model estimates each team's exposure from the starting state and supplied stint length. It uses the same points-per-possession scoring models as the observed-count comparison. The MLP with predicted counts improves margin MAE by 0.0056 points over the minutes model, with a paired 95% interval of −0.0094 to −0.0018 for the difference. Its winner accuracy is 0.37 percentage points lower. This check still uses the realized stint length and a cohort selected using the reconstructed plays. [Predicted exposure results](outputs/expected_exposure/seed_42/RESULTS.md)

## Reproduce

Use fresh output directories. The baseline and type comparisons use seeds 42 and 43 by default. The encoder comparison was run once with each seed.

```sh
.venv/bin/python -m experiments.stints_system_improvements.types --output-dir /tmp/stint-context
.venv/bin/python -m experiments.stints_system_improvements.types --player-types --context-offsets /tmp/stint-context --output-dir /tmp/stint-types
.venv/bin/python -m experiments.stints_system_improvements.encoder_skip --context-offset-dir /tmp/stint-context --seed 42 --output-dir /tmp/stint-encoder-42
.venv/bin/python -m experiments.stints_system_improvements.encoder_skip --context-offset-dir /tmp/stint-context --seed 43 --output-dir /tmp/stint-encoder-43
.venv/bin/python -m experiments.stints_system_improvements.possessions --splits train dev test --output-dir /tmp/stint-possessions
.venv/bin/python -m experiments.stints_system_improvements.possession_models --cache /tmp/stint-possessions --output-dir /tmp/stint-possession-models
.venv/bin/python -m experiments.stints_system_improvements.expected_exposure --cache /tmp/stint-possessions --scoring-model-dir /tmp/stint-possession-models --output-dir /tmp/stint-expected-exposure
```
