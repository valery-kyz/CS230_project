# Playing time and recipient selection by attention head

This analysis uses the 325 earlier validation games and 286 games in the 2026–27 opening. Within each head and active player row, top-three minutes is the fraction of attention sent to the three recipients with the most actual minutes on their team in that game. Ties for third receive fractional credit. Self is the weight a player assigns to their own slot. Prior-year fallback is the attention mass on recipients whose profiles have the archived data source label older or newcomer. The court-time baseline distributes weight in proportion to recorded shared seconds among the same eligible recipients. Each row has at least two eligible recipients and receives equal weight. Distance from court time is half the sum of absolute differences between the two distributions.

For each stage and seed pair involving seed 42, the permutation of four heads with the most top recipient agreement on validation is fixed before evaluating the opening. The agreement column averages the four comparisons with seed 42, using the first maximum in each row for exact ties. The opponent data record shared court time and do not contain defensive assignments.

## Teammate attention

The opening covers 6,373 eligible source-player rows and validation covers 7,036. The percentages below use the original seed-42 model.

| Head | Top-three minutes, validation / opening | Self, validation / opening | Prior-year fallback, validation / opening | Attention distance from court time, opening | Same top recipient as matched peer, opening |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 33.2% / 30.9% | 5.9% / 5.4% | 5.2% / 6.3% | 89.1% | 27.0% |
| 2 | 26.5% / 27.1% | 10.5% / 8.6% | 3.3% / 2.9% | 88.2% | 30.5% |
| 3 | 25.7% / 27.1% | 2.7% / 4.4% | 3.1% / 3.1% | 88.3% | 23.6% |
| 4 | 39.4% / 40.0% | 18.0% / 18.7% | 3.0% / 6.0% | 87.2% | 37.0% |
| Court-time baseline | 35.9% / 35.6% | 20.0% / 20.0% | 13.5% / 10.7% | 0.0% | — |

Opening differences from the court-time baseline across the five matched versions of each head, in percentage points. Each cell gives the minimum and maximum across fits.

| Seed-42 head | Top-three minutes difference | Self difference | Prior-year fallback difference |
| --- | ---: | ---: | ---: |
| 1 | -5.3 to +4.8 | -18.4 to -8.7 | -6.4 to -4.3 |
| 2 | -11.4 to -0.2 | -19.3 to +4.1 | -9.1 to -5.5 |
| 3 | -8.5 to +13.5 | -19.6 to -4.9 | -7.6 to -5.1 |
| 4 | -2.2 to +6.7 | -18.9 to -1.3 | -7.0 to -4.1 |

In the 1,962 opening rows where all eligible recipients have a prior-year profile, the court-time baseline assigns 37.8% to the three players with the most minutes. Heads 1 through 4 of seed 42 assign 29.1%, 31.4%, 27.8%, 41.5%. Across all five matched runs, the ranges in the same order are 26.5%–42.9%, 25.5%–38.2%, 27.8%–58.5%, 33.8%–48.5%.

Validation-based head assignments in seed-42 order are 142 → 4, 1, 2, 3. 242 → 3, 4, 1, 2. 342 → 1, 4, 3, 2. 442 → 3, 2, 1, 4.

## Opponent attention

The opening covers 6,373 eligible source-player rows and validation covers 7,036. The percentages below use the original seed-42 model.

| Head | Top-three minutes, validation / opening | Self, validation / opening | Prior-year fallback, validation / opening | Attention distance from court time, opening | Same top recipient as matched peer, opening |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.6% / 36.3% | — | 13.5% / 10.1% | 34.7% | 18.9% |
| 2 | 20.4% / 12.2% | — | 18.2% / 18.2% | 71.0% | 39.4% |
| 3 | 32.1% / 31.3% | — | 21.8% / 20.4% | 30.5% | 33.3% |
| 4 | 30.5% / 32.9% | — | 25.1% / 20.9% | 27.8% | 31.7% |
| Court-time baseline | 37.8% / 37.5% | — | 13.3% / 10.3% | 0.0% | — |

Opening differences from the court-time baseline across the five matched versions of each head, in percentage points. Each cell gives the minimum and maximum across fits.

| Seed-42 head | Top-three minutes difference | Self difference | Prior-year fallback difference |
| --- | ---: | ---: | ---: |
| 1 | -5.2 to +0.7 | — | -0.2 to +22.8 |
| 2 | -28.5 to -21.7 | — | +0.0 to +7.9 |
| 3 | -14.1 to -4.1 | — | +4.1 to +16.2 |
| 4 | -8.4 to -0.4 | — | +1.3 to +10.6 |

In the 1,782 opening rows where all eligible recipients have a prior-year profile, the court-time baseline assigns 39.0% to the three players with the most minutes. Heads 1 through 4 of seed 42 assign 35.9%, 8.9%, 32.0%, 35.6%. Across all five matched runs, the ranges in the same order are 33.9%–40.0%, 6.2%–18.8%, 24.8%–35.7%, 30.4%–39.7%.

Validation-based head assignments in seed-42 order are 142 → 3, 2, 4, 1. 242 → 3, 1, 2, 4. 342 → 4, 3, 2, 1. 442 → 3, 2, 4, 1.

## Reproduction

With the five saved original checkpoints, run

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_head_rotation
```
