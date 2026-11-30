# Basketball profiles receiving attention

Each entry compares the recipient profile weighted by the full attention row to the profile weighted by seconds shared with that same query player. A positive entry means attention favors a higher value than court-time exposure alone. Each eligible query player in each game counts equally. The 2026–27 opening has 286 games and the earlier validation block has 325.

The opening contributes 6,373 teammate rows and 6,373 opponent rows per head. Each has at least two eligible recipients. The teammate block includes the player's own slot. The opponent block reads representations already updated by teammate attention. Its recipient associations refer to the player occupying each slot.

Traits are the model's pregame player inputs, translated back from training-standardized units. Rate columns are per 100 possessions. MPG is profile minutes per game. Usage and tag columns give percentage-point shifts. Position tags can overlap. Inputs include training-distribution clipping and imputation. For missing prior-season profiles, the model uses earlier available profiles and its date-aware fallback. A prior-profile shift measures the preference for having an immediately previous season profile. Actual shared court seconds come from the completed game. Estimates are descriptive and repeated appearances by a player contribute multiple rows.

The five models use seeds 42, 142, 242, 342 and 442. Within each stage, heads were matched to seed 42 by the permutation with the most identical top recipient choices on validation games. Matching was fixed before measuring the opening. Head numbers below belong to the seed-42 reference.

## Profiles by head on the opening

The first table reports seed 42. The second reports the median for each matched head across all five seeds.

### Seed 42

| Stage | Head | Points/100 | Assists/100 | Rebounds/100 | 3PA/100 | Usage (pp) | MPG | Guard tag (pp) | Center tag (pp) | Prior profile (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teammate | 1 | -0.67 | -0.02 | -0.52 | +0.52 | -0.62 | -1.50 | +5.16 | -1.54 | +4.34 |
| Teammate | 2 | -0.72 | -0.36 | +2.58 | -2.17 | -1.12 | -2.36 | -15.60 | +23.49 | +7.82 |
| Teammate | 3 | -0.60 | -0.59 | +2.78 | -1.83 | -1.15 | -1.08 | -15.16 | +25.97 | +7.58 |
| Teammate | 4 | +2.87 | +1.05 | +0.15 | +0.44 | +1.91 | +1.00 | +12.67 | +4.43 | +4.65 |
| Opponent | 1 | -0.48 | +0.06 | -1.26 | +0.95 | -0.36 | +0.52 | +9.87 | -8.70 | +0.21 |
| Opponent | 2 | -4.26 | -1.21 | +1.41 | -1.83 | -3.36 | -7.12 | -16.90 | +11.11 | -7.87 |
| Opponent | 3 | -1.13 | -0.25 | -0.26 | +0.05 | -0.79 | -1.73 | -3.23 | -3.65 | -10.03 |
| Opponent | 4 | -0.40 | -0.13 | +0.42 | -0.42 | -0.14 | -1.96 | -8.06 | +0.99 | -10.61 |

### Median across five aligned runs

| Stage | Head | Points/100 | Assists/100 | Rebounds/100 | 3PA/100 | Usage (pp) | MPG | Guard tag (pp) | Center tag (pp) | Prior profile (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teammate | 1 | +1.22 | +0.57 | +0.38 | -0.05 | +0.92 | +0.56 | +7.64 | +5.41 | +4.82 |
| Teammate | 2 | +0.80 | +0.10 | +1.40 | -0.99 | +0.08 | -0.72 | -4.23 | +15.73 | +7.82 |
| Teammate | 3 | +0.10 | +0.13 | +1.44 | -1.09 | -0.46 | -0.99 | -5.57 | +15.35 | +6.08 |
| Teammate | 4 | +2.46 | +0.84 | +0.70 | -0.42 | +1.75 | +0.66 | +3.17 | +10.73 | +4.68 |
| Opponent | 1 | -0.43 | +0.06 | -0.26 | +0.05 | -0.36 | -0.87 | +0.87 | -2.86 | -3.09 |
| Opponent | 2 | -4.26 | -1.18 | +0.47 | -0.79 | -3.36 | -7.23 | -8.86 | +1.86 | -2.32 |
| Opponent | 3 | -1.13 | -0.25 | -0.41 | +0.05 | -0.79 | -1.73 | -1.78 | -4.36 | -9.71 |
| Opponent | 4 | -0.41 | -0.13 | +0.29 | -0.37 | -0.30 | -1.30 | -4.90 | +1.70 | -2.56 |

## Consistency across seeds and time

Each cell gives the range of the five opening contrasts, followed by the count out of five for which both validation and opening agreed with the direction of the median opening contrast. Magnitudes close to zero can change sign readily. These descriptive counts share games and players.

| Stage | Head | Points/100 | Assists/100 | Rebounds/100 | 3PA/100 | Usage (pp) | MPG | Guard tag (pp) | Center tag (pp) | Prior profile (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teammate | 1 | -0.7…+2.6 (4/5) | -0.0…+0.9 (4/5) | -0.5…+0.8 (3/5) | -0.2…+0.5 (1/5) | -0.6…+1.7 (4/5) | -2.6…+1.2 (3/5) | -0.5…+9.0 (3/5) | -1.5…+12.1 (3/5) | +4.3…+6.4 (5/5) |
| Teammate | 2 | -0.9…+1.3 (2/5) | -0.4…+0.7 (3/5) | +0.8…+3.0 (5/5) | -2.3…-0.6 (5/5) | -1.1…+0.9 (2/5) | -3.2…+0.3 (3/5) | -15.6…+2.3 (4/5) | +10.8…+32.0 (5/5) | +5.5…+9.1 (5/5) |
| Teammate | 3 | -0.6…+4.1 (3/5) | -0.6…+0.9 (2/5) | +0.8…+2.8 (5/5) | -1.8…-0.4 (5/5) | -1.1…+3.0 (2/5) | -1.3…+1.2 (3/5) | -15.2…+0.1 (4/5) | +8.6…+26.0 (5/5) | +5.1…+7.6 (5/5) |
| Teammate | 4 | +0.6…+2.9 (5/5) | +0.7…+1.1 (5/5) | +0.1…+1.3 (5/5) | -0.6…+0.4 (3/5) | +0.2…+1.9 (5/5) | -0.4…+1.0 (4/5) | -0.8…+12.7 (4/5) | +4.4…+16.4 (5/5) | +4.1…+7.0 (5/5) |
| Opponent | 1 | -0.9…+0.1 (4/5) | -0.4…+0.3 (2/5) | -1.3…+1.0 (4/5) | -1.1…+0.9 (2/5) | -0.7…+0.1 (3/5) | -1.9…+0.5 (3/5) | -19.3…+9.9 (2/5) | -8.7…+3.3 (3/5) | -22.8…+0.2 (4/5) |
| Opponent | 2 | -4.6…-2.5 (5/5) | -1.4…-0.7 (5/5) | -0.5…+1.7 (2/5) | -2.1…+0.1 (4/5) | -3.5…-1.8 (5/5) | -8.7…-6.3 (5/5) | -17.6…-1.7 (4/5) | -4.0…+11.1 (2/5) | -7.9…-0.0 (3/5) |
| Opponent | 3 | -1.8…-0.7 (5/5) | -0.3…-0.0 (4/5) | -0.6…-0.2 (5/5) | -0.0…+0.1 (2/5) | -1.2…-0.4 (5/5) | -3.7…-1.2 (5/5) | -3.2…+2.6 (3/5) | -6.9…-2.5 (5/5) | -16.2…-4.1 (5/5) |
| Opponent | 4 | -1.3…+0.1 (4/5) | -0.4…-0.1 (5/5) | +0.2…+0.4 (5/5) | -0.4…-0.2 (5/5) | -1.1…+0.0 (4/5) | -2.0…-0.5 (5/5) | -8.1…-4.0 (5/5) | +0.6…+3.1 (3/5) | -10.6…-1.3 (5/5) |

## Sensitivity to missing player profiles

These rows have complete basketball traits in the immediately preceding regular-season profiles for every eligible recipient. Each underlying stat passed the model’s source-data cleaning rules before imputation. This restriction preserves the model's full recipient list and original weights on each retained row. The opening includes 1,793 teammate rows and 1,598 opponent rows in this subset. Cells give the median shift across the five matched runs and the count of runs sharing its sign on the restricted opening.

| Stage | Head | Points/100 | Assists/100 | Rebounds/100 | 3PA/100 | Usage (pp) | MPG | Guard tag (pp) | Center tag (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teammate | 1 | +1.01 (3/5) | +0.55 (3/5) | +0.36 (3/5) | -0.13 (3/5) | +0.76 (3/5) | -0.18 (5/5) | +2.10 (3/5) | +2.94 (4/5) |
| Teammate | 2 | +0.06 (3/5) | -0.11 (3/5) | +1.68 (5/5) | -0.97 (5/5) | -0.42 (3/5) | -1.29 (4/5) | -15.69 (5/5) | +15.83 (5/5) |
| Teammate | 3 | +0.03 (3/5) | +0.03 (3/5) | +1.90 (5/5) | -0.74 (4/5) | -0.35 (3/5) | -1.78 (4/5) | -11.94 (5/5) | +16.32 (5/5) |
| Teammate | 4 | +1.22 (4/5) | +0.47 (5/5) | +1.29 (5/5) | -1.03 (4/5) | +0.84 (3/5) | -1.35 (4/5) | -7.55 (3/5) | +13.95 (5/5) |
| Opponent | 1 | -0.02 (3/5) | -0.03 (3/5) | -0.32 (3/5) | +0.25 (3/5) | -0.27 (3/5) | +0.08 (3/5) | +2.12 (4/5) | -2.90 (3/5) |
| Opponent | 2 | -5.60 (5/5) | -1.55 (5/5) | +0.33 (4/5) | -0.87 (4/5) | -4.42 (5/5) | -7.92 (5/5) | -11.89 (5/5) | +3.42 (5/5) |
| Opponent | 3 | -1.20 (5/5) | -0.25 (5/5) | -0.50 (5/5) | +0.23 (5/5) | -0.96 (5/5) | -1.34 (5/5) | +3.62 (4/5) | -3.05 (5/5) |
| Opponent | 4 | -0.38 (4/5) | -0.12 (5/5) | +0.22 (5/5) | -0.28 (5/5) | -0.35 (4/5) | -0.87 (5/5) | -3.03 (5/5) | +3.23 (5/5) |

The feature columns in order are `base_p100_PTS`, `base_p100_AST`, `base_p100_REB`, `base_p100_FG3A`, `advanced_USG_PCT`, `base_pg_MIN`, `POSITION_G`, `POSITION_C`, `has_season_profile`.

The validation-based head permutations are listed in seed order. Each group gives that seed's native head numbers for reference heads 1 to 4.

- Teammate 42 (1 2 3 4), 142 (4 1 2 3), 242 (3 4 1 2), 342 (1 4 3 2), 442 (3 2 1 4).
- Opponent 42 (1 2 3 4), 142 (3 2 4 1), 242 (3 1 2 4), 342 (4 3 2 1), 442 (3 2 4 1).

## Reproduction

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.basketball_head_traits
```
