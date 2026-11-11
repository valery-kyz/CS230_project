# Method and training

**Question:** how much can player profiles explain game winners and which lineup outscores another within a game?

Data cover the 2023–24, 2024–25, and 2025–26 NBA seasons, with regular-season and playoff profiles kept separate. Profiles join by `(season, season_type, player_id)`. Identity columns and team win/loss records are excluded from player inputs.

Source: NBA Stats API game rotations, play-by-play, traditional box scores, and season aggregates (traditional/advanced statistics, tracking, shooting, hustle, defense, and biography). Explicit made-shot/free-throw events reconstruct stint scoring; box-score totals verify final game scores.

## Player input feature groups

![Player input features grouped by capability, including synergy and off-ball support](diagrams/player_input_features.png)

[Vector diagram](diagrams/player_input_features.svg) · [Complete field mapping](diagrams/player_feature_groups.json) · [Render source](diagrams/render_player_features.py)

The diagram assigns all 507 existing player inputs to explanatory groups and lists representative properties. The synergy group contains 10 individual teamwork indicators. The models receive flat feature vectors; starting score/clock context and actual whole-game pooling weights enter separately.

## Inputs and labels

| | Whole game | Stints |
|---|---|---|
| Example | One complete game | One unchanged 5-vs-5 interval |
| Player encoder | 507 → 32 ReLU → 8 ReLU | 507 → 64 ReLU → 32 ReLU |
| Team pooling | Sum of embeddings × normalized actual minutes | Mean of five embeddings |
| Extra context | Learned home bias | Starting margin / 20, elapsed minutes / 48, home bias |
| Shared scorer | 32 → 16 → 8 → 1 | 130 → 64 → 32 → 1 |
| Parameters | 17,194 | 45,090 |
| Binary label | Home game points > away game points | Home stint points > away stint points |

Each scorer sees `[H, A, H−A, H×A]`, plus context for stints. The logit is the forward score minus the reversed score, plus the venue bias. Swapping teams, signed context, and venue negates the logit in evaluation mode. Player order does not matter. Neither model uses attention, recurrent memory, or player-pair interaction minutes.

Stints require duration **≥60 seconds** and a nonzero point margin. A start-only garbage-time heuristic excludes Q4 intervals with at most two combined starting players and absolute leads ≥25 points with >9 minutes remaining, ≥20 with >6–9 minutes, or ≥10 with ≤6 minutes. These are heuristic exclusions, not official garbage-time labels. Whole games keep all positive-minute participants, including garbage time and overtime.

## Preprocessing and optimization

Invalid values and unstable rate statistics with <30 source minutes are treated as missing. Continuous features are clipped at training-profile percentiles 0.5/99.5, mean-imputed, and standardized. Binary fields are unscaled; the missingness fraction stays in [0,1]. Fit preprocessing only on unique player profiles used by retained training examples; reuse it unchanged for dev/test.

Train through 2025-11-07; dev through 2026-01-30; later games form test. All stints from a game stay together. Both models use equal-example BCE with logits and Adam. Individual minutes weight **whole-game pooling**, not loss. Stint duration does not weight BCE. Whole-game dropout is 0.25; stint dropout is 0.1 with matrix-only L2=0.001. Biases are exempt from L2.

Epoch zero records the untrained model. Save the minimum-dev-BCE checkpoint; early stopping uses patience 20/12 for whole games/stints. Accuracy and BCE compare the selected model with a constant training-prior baseline. Training never reads test arrays.
