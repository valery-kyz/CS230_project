# Teammate attention across five training seeds

The comparison covers 286 games in the 2026–27 opening. Each model contributes 6,373 player-game rows across both teams and 25,492 player-head rows. Each active query player has at least two eligible players, including their own slot.

Individual heads assigned an average of **98.09%** to their top recipient. Pooling all 20 head distributions for the same player gives a mean largest weight of **39.15%**. This pooled map summarizes how the members allocate attention. The ensemble predicts by averaging game win probabilities.

| Seed | Mean largest weight within a head |
| --- | ---: |
| 42 | 98.75% |
| 142 | 98.55% |
| 242 | 97.03% |
| 342 | 97.47% |
| 442 | 98.65% |

## Reproducibility of the selected player

For each of the 10 seed pairs, we compared all 24 possible head matchings on the 325 prior validation games and fixed the matching with the most agreement. The opening-game table counts when a pair of matched heads selected the same teammate for the same player. An exact tie within a row goes to the first eligible slot attaining the maximum. Across seed pairs, the mean agreement was **30.18%**, ranging from **23.30%** to **39.83%**.

| Seeds | Second seed's heads matched to the first seed's heads 1–4 | Same top player | Agreement |
| --- | --- | ---: | ---: |
| 42 and 142 | 4, 1, 2, 3 | 7,369/25,492 | 28.91% |
| 42 and 242 | 3, 4, 1, 2 | 8,352/25,492 | 32.76% |
| 42 and 342 | 1, 4, 3, 2 | 7,701/25,492 | 30.21% |
| 42 and 442 | 3, 2, 1, 4 | 6,674/25,492 | 26.18% |
| 142 and 242 | 4, 1, 2, 3 | 7,385/25,492 | 28.97% |
| 142 and 342 | 3, 1, 2, 4 | 10,153/25,492 | 39.83% |
| 142 and 442 | 1, 2, 3, 4 | 5,939/25,492 | 23.30% |
| 242 and 342 | 4, 2, 1, 3 | 6,982/25,492 | 27.39% |
| 242 and 442 | 2, 3, 1, 4 | 9,381/25,492 | 36.80% |
| 342 and 442 | 4, 3, 1, 2 | 6,993/25,492 | 27.43% |

## Reproduction

With the five original forward models saved, run from the repository root.

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_five_seed_attention
```
