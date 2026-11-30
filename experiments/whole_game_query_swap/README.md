# Does the query player change whom a co-play head reads?

In the original demo checkpoint, replacing the player who supplies the query
changed the top teammate in 55–73% of comparisons, depending on the head.
The change also had a basketball direction. Given the same options and shared
minutes, teammate head 3 assigned more attention to centers when the query came
from a guard. Teammate head 2 showed the opposite tendency.

## Original checkpoint

Seed 42 has 590 held-out games. For each player, we tried every other active
player on the same roster as a query donor, giving 124,898 ordered swaps per
attention block across both teams. Only the query changed. Each original row
kept its partner vectors, eligible players and shared court seconds. For the
opponent block, we used the already-computed teammate-adjusted vectors for
both teams.

| Head | Top teammate changed | Top teammate changed with both query players removed from choices | Top opponent changed | Change in attention to teammate centers under a guard query vs. a center query (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 56.3% | 55.6% | 59.6% | −9.5 pp [−11.3, −7.7] |
| 2 | 72.6% | 70.2% | 41.6% | −17.5 pp [−20.5, −14.8] |
| 3 | 69.7% | 69.0% | 27.5% | +24.5 pp [+23.0, +26.2] |
| 4 | 55.1% | 54.5% | 60.9% | +2.8 pp [+1.2, +4.3] |

The last column compares guard and center queries directly. We paired every
active guard with every active center on the same roster. For each existing
overlap row, we removed both donors from the teammate choices and gave both
queries the same remaining choices and shared seconds. We kept comparisons
where at least one center and one non-center remained eligible. This gave
115,909 comparisons across 879 team appearances in 548 games. Positive
values mean the guard query assigned a larger share of its attention to the
remaining centers. Position labels come from the player profiles, including
guard-forwards with guards and forward-centers with centers.

Opponent heads showed smaller differences in attention to opposing centers
under guard versus center queries (−1.6, −1.3, +1.5 and −0.1 percentage
points for heads 1–4). Frequent changes in the selected opponent can coexist
with a small change in the selected opponent's position.

## One game

In Golden State's January 4, 2024 game against Denver (`0022300478`), teammate
head 2 put virtually all its weight on Brandin Podziemski with Stephen Curry's
query. Replacing only that query with Kevon Looney's shifted virtually all the
weight to Trayce Jackson-Davis. The comparison used Curry's actual shared time
with both players (14:51 and 10:32, respectively) and still held after removing
Curry and Looney from the choices. It describes the fitted model's response
to swapping their queries. Identifying an on-court action such as a pass or a
screen would require possession-level evidence.

## Other random splits

Each split uses its own saved checkpoint and 590 held-out games. The table
shows the change in attention to teammate centers in percentage points under
a guard query compared with a center query.

| Split seed | Games with eligible role comparisons | Head 1 | Head 2 | Head 3 | Head 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 548 | −9.5 | −17.5 | +24.5 | +2.8 |
| 43 | 566 | +1.2 | −5.9 | −4.9 | −5.8 |
| 44 | 560 | −4.5 | +7.7 | +29.8 | −16.8 |

Every teammate head changed its top remaining teammate in at least half of
swaps on all three fits, even after excluding both query players. The direction
and size of the position preference varied by fit. These split comparisons
also change the training data and test sample, and their test sets partially
overlap.

## Calculation and reproduction

The saved model exposes each head's scaled query–key dot products before
masking. For a fixed overlap row, the experiment takes the donor's dot
products, adds the original row's log-overlap prior, and applies the original
eligibility mask and softmax. Using the original player as donor reproduces
the saved model's attention weights. A query-independent score control
produced zero movement and zero role contrast. We also verified all three
checkpoints' ordinary test logits against the archived predictions (largest
absolute difference below 0.000002).

Within each overlap row, we averaged equally over eligible swaps or
guard–center pairs. We weighted rows by each original player's game minutes,
then averaged the supported sides of a game and gave each supported game
equal weight. Intervals are pointwise 95% percentiles from 2,000 whole-game
bootstrap resamples within each fit. They describe variation across games
for that checkpoint. Each swap exchanges the whole query representation, so
role differences can also reflect features correlated with position.

Run the experiment from the repository root.

```sh
PYTHONPATH=project_demo .venv/bin/python -m experiments.whole_game_query_swap.analyze
```

The script writes [results.json](results.json) for each split, block and
head. The JSON stores proportions. Multiply by 100 for percentages or
percentage-point differences. It also includes total attention moved (half
the sum of the absolute weight changes) and the change in the attention-weighted
partner assist rate, using the clipped and imputed profile values supplied to
the model.
