# Package overview

Run from the repository root with the virtual environment activated.

```bash
PYTHONPATH=project_demo python -m nba_lineup_demo.report_replay --game-id 0022600115
```

Choose a game ID from the [list](../reproduction/examples/answers.csv).

| File or folder | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Configures the Keras backend. |
| [`models/`](models/README.md) | Defines Ridge, attention, and co-play MLP models. |
| [`report_replay.py`](report_replay.py) | Scores one prepared game with Ridge and both five-fit ensembles. |
