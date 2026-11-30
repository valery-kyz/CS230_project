# One teammate head supervised by assist recipients

Model 2 uses the original win-only ridge + co-play architecture, with four
heads and the original player, minute and rotation inputs. Head 1 receives a
second training signal. For each recorded assist from player $i$ to player
$j$, the auxiliary loss contributes $-\log A^{(1)}_{ij}$, where $A$ is the
same pre-dropout distribution used to read teammate values. The implementation
uses a masked log-softmax of the existing scores to keep the loss finite even
when an attention weight underflows to zero. The loss averages over labeled
assists in each minibatch, including both teams. Passers with zero labeled
assists have zero weight in this objective. The win loss still uses every game.

The fit-only graph shares all parameters with the ordinary game model. Assist
gradients go directly to the first eight output channels of the teammate query
and key projections and through those projections to the shared player encoder.
The win loss reaches all heads and their value projections. The exported model
takes the original seven game input tensors. [Loss and training view](run.py)
and [numerical gradient check](test_model.py).

## Labels and split protocol

The preparation matches credited assists on made shots to the shooting team’s
roster using names and scorer IDs. It keeps unique, distinct-player matches
whose passer-game counts reconcile with official box-score assists. Alignment
to each game model additionally requires active teammate slots with positive
shared time. Across the 11,439 historical games, 566,804 of 573,675 official
assists reconciled before the rotation check. On the 286 later games, 14,988
of 15,076 reconciled. An assist identifies the scorer of an assisted basket.
Unassisted possessions and ordinary passes do not supply recipient labels.

The split and training seeds are 45, 46 and 47. Each fit has 10,267 training
games, 582 validation games and 590 historical test games. The original
checkpoints, out-of-fold ridge offsets, initialization seeds, optimizer,
batch size (64), epoch limit (150) and validation-based early stopping follow
the [matched win-only experiment](../whole_game_teammate_pre_norm/README.md).
We compare auxiliary weights 0.02 and 0.10, selecting the checkpoint within
each run and then one common weight across seeds by validation win log loss.
Only the selected positive weight is scored on the historical test games and
the 286 regular-season games from October 20 through November 28, 2026.
The later panel uses prior-season player profiles and observed game rotations.
It has also been used to evaluate earlier architectures.

Receiver ranking credits each observed assist and splits credit among tied
top choices. For comparison with basketball baselines, all methods rank
eligible teammates excluding the passer. The report also measures all four
actual attention distributions with the original self entry included. One
baseline predicts in proportion to shared seconds. The other counts the
passer's earlier assists to each eligible scorer from training games strictly
before the evaluated game date, adding ten pseudo-assists distributed by
shared time. Pair history is used only to score that benchmark.

## Results

Mean validation win log loss selected 0.10 (0.4692) over 0.02 (0.4708).
The original win-only model scored 0.4722 on validation. The validation
advantage reversed on held-out games. [Full measurements](results.json)

| Win prediction | Original | Model 2 |
| --- | ---: | ---: |
| Historical test log loss | 0.5074 | 0.5392 |
| Historical test accuracy | 72.71% | 70.85% |
| Later-season log loss | 0.5788 | 0.5987 |
| Later-season accuracy | 65.73% | 64.80% |

The mean historical test log-loss increase was 0.0317 (paired 95% interval
+0.0155 to +0.0478). The later-season increase was 0.0200 (−0.0107 to
+0.0517). Intervals resample games, clustering repeated game IDs across seeds.

| Predicted assist recipient, passer excluded | Historical test top choice correct | Later-season top choice correct |
| --- | ---: | ---: |
| Original head 1 | 12.74% | 12.21% |
| Model 2 head 1 | 21.18% | 20.08% |
| Shared court time | 23.35% | 23.56% |
| Earlier training-pair assists, smoothed by shared time | 20.76% | 19.30% |

The three historical test splits supplied 91,970 labeled assist appearances,
including games repeated across splits. The later panel supplied 14,988
labeled assists across 286 distinct games. The supervised head improved over
the original head and pair-history benchmark. Shared minutes alone led on
both top-choice accuracy and recipient log loss. In the actual attention
rows, with self eligible, the supervised head's average largest weight was
26.0% on historical test passer rows with recorded assists. Heads 2–4 still
averaged 98.0–98.3% on the same rows.

## Reproduce

Run from the repository root with the existing baseline checkpoints and caches.

```sh
export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_assist_head.labels
.venv/bin/python -m unittest experiments.whole_game_assist_head.test_model
for seed in 45 46 47; do
  .venv/bin/python -m experiments.whole_game_assist_head.run --seed "$seed"
done
.venv/bin/python -m experiments.whole_game_assist_head.report
```
