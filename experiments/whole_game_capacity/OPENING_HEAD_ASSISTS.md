# Do the original teammate heads identify assist recipients?

Given the credited passer, each head ranks the other teammates who shared the court with that player. We compare the top-ranked player with the scorer of each recorded assisted basket. The shared-time baseline ranks the same players by seconds alongside the passer. Exact ties split credit. Self is excluded for all methods because a passer cannot assist themselves. The model originally permits self. This check uses recorded outcomes only for evaluation.

| Panel (games with labels / games in panel) | Seed | Assists checked / official | Shared time | Head 1 | Head 2 | Head 3 | Head 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior validation (325/325) | 42 | 17,261 / 17,277 | 22.91% | 10.92% | 13.45% | 13.63% | 12.61% |
| Prior validation (325/325) | 142 | 17,261 / 17,277 | 22.91% | 10.91% | 12.12% | 10.49% | 10.74% |
| Prior validation (325/325) | 242 | 17,261 / 17,277 | 22.91% | 15.64% | 11.91% | 13.39% | 14.43% |
| Prior validation (325/325) | 342 | 17,261 / 17,277 | 22.91% | 12.67% | 12.49% | 12.53% | 14.34% |
| Prior validation (325/325) | 442 | 17,261 / 17,277 | 22.91% | 12.25% | 16.00% | 13.58% | 14.77% |
| 2026–27 opening (285/286) | 42 | 14,988 / 15,076 | 23.56% | 9.93% | 14.53% | 14.80% | 10.93% |
| 2026–27 opening (285/286) | 142 | 14,988 / 15,076 | 23.56% | 10.06% | 11.37% | 8.87% | 8.95% |
| 2026–27 opening (285/286) | 242 | 14,988 / 15,076 | 23.56% | 16.83% | 10.58% | 12.98% | 13.57% |
| 2026–27 opening (285/286) | 342 | 14,988 / 15,076 | 23.56% | 12.51% | 11.00% | 10.92% | 14.99% |
| 2026–27 opening (285/286) | 442 | 14,988 / 15,076 | 23.56% | 11.79% | 16.07% | 13.46% | 15.06% |

Head numbers are native to each fit. Rows use reliably attributed passer-to-scorer events that match the game's active roster and observed court overlap. Replaying the same games across seeds reuses the same assists.

[Assist label construction](../whole_game_assist_head/labels.py) · [Receiver ranking](../whole_game_assist_head/assists.py)

Run from the repository root with the five original checkpoints and the cached assist labels.

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_head_assist_check
```
