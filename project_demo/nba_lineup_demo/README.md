# Package overview

The final report has two small commands: `python -m nba_lineup_demo.report_replay`
scores the portable saved models, and `python -m nba_lineup_demo.report_export`
rebuilds that bundle from the local experiment archive. Run
`python -m nba_lineup_demo --help` for the earlier shuffled comparison and
individual preparation and training stages.

| File or folder | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Sets the default Keras backend and defines the model IDs. |
| [`__main__.py`](__main__.py) | Parses CLI arguments and calls the selected stage. |
| [`compare.py`](compare.py) | Runs the matched experiments and writes their summary. |
| [`seasons.py`](seasons.py) | Defines profile lookup order and earlier experiment defaults. |
| [`download/`](download/README.md) | Collects profiles, stints, and box scores. |
| [`data/`](data/README.md) | Builds the cohort and prepares model inputs. |
| [`models/`](models/README.md) | Defines the three architectures. |
| [`train.py`](train.py) | Fits models, selects checkpoints, and writes bundles. |
| [`evaluate.py`](evaluate.py) | Scores saved models on the same games and reports metrics. |
| [`inspect.py`](inspect.py) | Shows one game's roster, overlap, and model diagnostics. |
| [`inference.py`](inference.py) | Loads a bundle and scores raw or prepared game inputs. |
| [`report_export.py`](report_export.py) | Copies the report checkpoints and prepared holdouts into a portable bundle. |
| [`report_replay.py`](report_replay.py) | Replays report metrics and scores new prepared vectors with five fits. |
