# Download

Collect NBA data for the 2023–24, 2024–25, and 2025–26 seasons.

- `profiles.py`: season-end player features; `catalog.py` defines the API queries.
- `stints.py`: five-player lineups, stint scoring, and starting score/time.
- `boxscores.py`: individual minutes, points, and starting-player roles.

Run from `project/`, with stints collected before box scores:

```bash
python -m download.profiles
python -m download.stints --include-playoffs
python -m download.boxscores
```

Files are saved under `data/raw/`.
