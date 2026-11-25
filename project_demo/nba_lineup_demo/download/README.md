# Download

Run from `project_demo/`. The default command collects profiles, stints, and
box scores in that order. Keep the same raw directory to reuse cached responses.

```bash
python -m nba_lineup_demo download --raw-dir data/raw_9seasons
python -m nba_lineup_demo download --raw-dir data/raw_9seasons --stage stints
```

- [`__init__.py`](__init__.py) runs all stages or the requested stage through `acquire()`.
- [`catalog.py`](catalog.py) defines the player profile queries.
- [`profiles.py`](profiles.py) collects prior regular-season profiles and feature metadata.
- [`stints.py`](stints.py) discovers games and reconstructs lineups from rotation and play-by-play data.
- [`boxscores.py`](boxscores.py) collects official player minutes and points.

The stage outputs go under `profiles/`, `stints/`, and `boxscores/` in the raw
directory. Documented rotation defects are recorded in the optional stint
exclusion report. Retrieval failures remain eligible for retry.
