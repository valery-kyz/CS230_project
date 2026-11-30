# Player-ID adjusted plus-minus against co-play on matched chronological openings

Each stint contributes its home-minus-away point differential, ten signed player-ID indicators and an unpenalized home-court term. The response is points per minute, weighted by stint minutes. Game margins sum predicted stint rates times observed minutes. New players start at zero, the ridge prior mean. Every eligible training stint, including short and tied stints, is retained.

Within each outer training fold, the earliest three quarters of games fit a model for each candidate. The remaining quarter, split on whole dates, supplies out-of-time margins to fit a positive win-logit slope. Candidate models then fit the entire outer training fold. The earlier checkpoint-validation period chooses the penalty (25, 100, 400, 1,600, 6,400 or 25,600 minute units) and data half-life (365 days, 1,095 days or no decay) by win log loss. The opening is scored once for that selection. The other predictors use the archived game-date checkpoint families and identical test game IDs.

| Opening | Train | Validation | Opening games | Training stints | Penalty | Half-life days | Logit scale | New players | Their test-minute share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023-24 | 6,874 | 326 | 287 | 207,911 | 1,600 | 1095 | 0.1153 | 76 | 7.10% |
| 2024-25 | 8,173 | 326 | 287 | 246,167 | 400 | 365 | 0.0915 | 74 | 7.83% |
| 2025-26 | 9,478 | 328 | 283 | 284,876 | 1,600 | 365 | 0.1274 | 69 | 7.58% |
| 2026-27 | 10,790 | 325 | 286 | 325,962 | 400 | 365 | 0.0971 | 70 | 7.86% |

Each cell gives winner accuracy, log loss, accuracy including the five-point near misses, and Brier score. Earlier openings receive equal weight. For the near-miss score the positive margin scale is fitted solely on earlier validation games.

| Model | Earlier three | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
|---|---:|---:|---:|---:|---:|
| Player-ID RAPM | 66.61% / 0.6229 / 69.18% / 0.2164 | 67.60% / 0.6135 / 70.38% / 0.2122 | 68.99% / 0.6128 / 70.73% / 0.2113 | 63.25% / 0.6425 / 66.43% / 0.2257 | 66.78% / 0.6225 / 69.58% / 0.2169 |
| Profile ridge | 68.38% / 0.6081 / 70.48% / 0.2095 | 69.69% / 0.6123 / 71.08% / 0.2109 | 66.55% / 0.6113 / 70.03% / 0.2107 | 68.90% / 0.6006 / 70.32% / 0.2069 | 62.59% / 0.6114 / 65.73% / 0.2126 |
| Ridge + co-play, five seeds | 71.53% / 0.5339 / 75.74% / 0.1812 | 69.69% / 0.5641 / 74.22% / 0.1903 | 72.13% / 0.5246 / 75.26% / 0.1792 | 72.79% / 0.5131 / 77.74% / 0.1740 | 67.13% / 0.5579 / 71.33% / 0.1941 |

Paired bootstrap differences below subtract RAPM from the five-seed hybrid. Each of the 4,000 draws resamples games within each opening with the fits held fixed.

| Opening | Accuracy difference, pp | Log-loss difference | Near-miss difference, pp | Brier difference |
|---|---:|---:|---:|---:|
| Earlier three | +4.92 (+2.00, +7.95) | -0.0890 (-0.1082, -0.0698) | +6.56 (+3.74, +9.48) | -0.0352 (-0.0436, -0.0268) |
| 2026-27 | +0.35 (-5.24, +5.95) | -0.0646 (-0.1089, -0.0190) | +1.75 (-4.20, +7.69) | -0.0229 (-0.0422, -0.0032) |

Game-margin errors below are in points. RAPM supplies its native margin, and the hybrid's logit is converted to points with the fold's earlier validation games. Historical values average the three per-opening MAEs and RMSEs equally.

| Opening | RAPM MAE | Hybrid MAE | RAPM RMSE | Hybrid RMSE |
|---|---:|---:|---:|---:|
| Earlier three | 10.82 | 8.72 | 13.65 | 11.29 |
| 2023-24 | 10.43 | 9.23 | 13.33 | 11.87 |
| 2024-25 | 10.73 | 8.14 | 13.36 | 10.54 |
| 2025-26 | 11.31 | 8.78 | 14.27 | 11.47 |
| 2026-27 | 11.94 | 10.32 | 15.11 | 13.63 |

Reproduce from the repository root with the project virtual environment.

```sh
PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.opening_rapm
```
