# Package overview

Run `python -m nba_lineup_demo --help` from the demo root to see the commands.
The main command is `compare`. It prepares the nine-season opening-with-fallback
data, fits the three models, and evaluates shared test games. The individual
stage commands also support repeatable offline checks.

| File or folder | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Sets the default Keras backend and defines the model IDs. |
| [`__main__.py`](__main__.py) | Parses CLI arguments and calls the selected stage. |
| [`compare.py`](compare.py) | Runs the matched experiments and writes their summary. |
| [`seasons.py`](seasons.py) | Defines profile lookup order and main experiment defaults. |
| [`download/`](download/README.md) | Collects profiles, stints, and box scores. |
| [`data/`](data/README.md) | Builds the cohort and prepares model inputs. |
| [`models/`](models/README.md) | Defines the three architectures. |
| [`train.py`](train.py) | Fits models, selects checkpoints, and writes bundles. |
| [`evaluate.py`](evaluate.py) | Scores saved models on the same games and reports metrics. |
| [`inspect.py`](inspect.py) | Shows one game's roster, overlap, and model diagnostics. |
| [`inference.py`](inference.py) | Loads a bundle and scores raw or prepared game inputs. |
