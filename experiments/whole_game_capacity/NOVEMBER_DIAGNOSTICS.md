# November 2026 model performance

Both periods use frozen checkpoints from the midseason chronological fit and completed-game rotations. November 13 was identified after looking at 90-game blocks. These periods use whole calendar dates.

| Measure | October 20–November 13 | November 14–28 |
| --- | ---: | ---: |
| Ensemble winner accuracy | 130/183 (71.0%) | 55/103 (53.4%) |
| Ensemble win log loss | 0.5189 | 0.6815 |
| Average ensemble confidence in selected team | 70.4% | 67.4% |
| Ensemble picks with at least 75% confidence | 60/64 (93.8%) | 19/26 (73.1%) |
| Home team won | 97/183 (53.0%) | 51/103 (49.5%) |
| Ridge alone from the refitted hybrid | 127/183 (69.4%) | 53/103 (51.5%) |
| Refitted ridge plus attention | 130/183 (71.0%) | 54/103 (52.4%) |
| Team strength from prior season only | 123/183 (67.2%) | 56/103 (54.4%) |
| Team strength updated through the previous day | 123/183 (67.2%) | 64/103 (62.1%) |
| Player minutes covered by prior profiles | 90.64% | 90.80% |
| Mean largest teammate weight, ensemble members | 91.64% | 92.27% |
| Mean largest opponent weight, ensemble members | 42.10% | 42.33% |

## Accuracy by final scoring margin

| Final margin | Through November 13 | November 14–28 |
| --- | ---: | ---: |
| 1–5 | 19/36 (52.8%) | 10/31 (32.3%) |
| 6–10 | 37/53 (69.8%) | 15/27 (55.6%) |
| 11–20 | 41/54 (75.9%) | 18/29 (62.1%) |
| 21+ | 33/40 (82.5%) | 12/16 (75.0%) |

Weighting the earlier accuracy within each margin range by the later distribution gives 68.4% accuracy. Final margins are a postgame description. The calculation quantifies the association of the changing margin mix with accuracy and is sensitive to the bins.

The team-strength benchmark ranks teams by average scoring margin in the 1,230 games of the 2025–26 regular season. Its home adjustment is the prior season’s mean home margin. The updated version gives that prior rating the weight of ten games and adds only 2026–27 results available through the preceding day. Both rules use the same home adjustment. The updated benchmark is an exploratory diagnostic.

[Team-strength calculation](november_strength.py) · [Model and data protocol](MIDSEASON.md)
