# Season-end fallback on the matched chronological split

The historical training and validation games use the preceding regular-season profile first. If it is missing, the model uses the final profile from the game's own season and phase where available. That fallback can include games played after the game being scored, including dates beyond the split boundary.

The two hybrids trained on the same split as the strict opening-profile comparison, using seed 42 and an identical ridge baseline within each protocol. Validation selected epoch 33 for the original hybrid and 10 for the two-layer query model. [Historical split and profile coverage](artifacts/chronological_midseason_fallback_2026_27/protocol.json)

| Historical split | Prior-season appearances | Season-end appearances | Still missing | Share of minutes supplied by fallback |
| --- | ---: | ---: | ---: | ---: |
| Train | 198,308 | 31,263 | 0 | 10.47% |
| Validation | 6,026 | 1,010 | 0 | 12.10% |
| Test | 6,012 | 1,046 | 0 | 13.18% |

## Historical validation with season-end fallback

The 325 games from January 23 through March 12, 2026 selected the hybrids' checkpoints. Their accuracy and log loss use retrospective season-end information for the fallback players.

| Model | Selected epoch | Correct picks | Accuracy | Win log loss |
| --- | ---: | ---: | ---: | ---: |
| Ridge alone | — | 236/325 | 72.62% | 0.5872 |
| Original ridge + co-play | 33 | 251/325 | 77.23% | 0.4983 |
| Ridge + co-play with tanh and two-layer queries | 10 | 248/325 | 76.31% | 0.4912 |

## Withholding season-end profiles on the late 2025–26 test

On the same 324 held-out games, we replaced the 1,046 season-end player appearances with the missing-profile vector used for new players in 2026–27. Each fit keeps the same weights, player minutes, and court overlaps. Cells give correct picks and log loss.

| Model | Season-end profiles available | Season-end profiles withheld |
| --- | ---: | ---: |
| Ridge alone | 241/324 (74.38%) / 0.5305 | 233/324 (71.91%) / 0.5718 |
| Original ridge + co-play | 248/324 (76.54%) / 0.4737 | 237/324 (73.15%) / 0.5132 |
| Ridge + co-play with tanh and two-layer queries | 255/324 (78.70%) / 0.4554 | 247/324 (76.23%) / 0.5058 |

## 2026–27 season opening

The forward panel contains 286 completed games from 2026-10-20 to 2026-11-28. Each checkpoint uses its own training preprocessor on the same 2025–26 regular-season profiles. Those profiles covered 90.70% of official player minutes. The 2026–27 season is in progress, so the 67 of 484 active players without a prior-season profile use the missing-profile vector and retain their game minutes and overlap.

Each cell gives correct winner picks, accuracy and win log loss on the 2026–27 panel.

| Model | Historical strict opening profiles | Historical season-end fallback |
| --- | ---: | ---: |
| Ridge alone | 180/286 (62.94%) / 0.6185 | 186/286 (65.03%) / 0.6204 |
| Original ridge + co-play | 184/286 (64.34%) / 0.5819 | 187/286 (65.38%) / 0.5946 |
| Ridge + co-play with tanh and two-layer queries | 183/286 (63.99%) / 0.6106 | 183/286 (63.99%) / 0.6077 |

## When the hybrids changed ridge’s pick in 2026–27

Positive log-loss gains mean the hybrid assigned better probabilities than ridge on average within that group. All three models here used season-end fallback in historical training.

| Hybrid | Same pick | Changed pick | Ridge errors corrected | New errors | Log-loss gain on same picks | Log-loss gain on changed picks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ridge + co-play | 261 | 25 | 13 | 12 | +0.0321 | -0.0401 |
| Ridge + co-play with tanh and two-layer queries | 245 | 41 | 19 | 22 | +0.0427 | -0.1663 |

## Reproduction

Use the [midseason experiment environment](MIDSEASON.md#reproduce) and run from the repository root.

```sh
.venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_data
.venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --fit original
.venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --fit tanh_q
.venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --report
```
