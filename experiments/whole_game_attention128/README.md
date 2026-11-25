# Whole games: 128D identities, set attention and opponent cross-attention

This experiment keeps all **507 fixed player statistics** and compares learned
player IDs and roster interactions with **BCE-only loss**. All models retain
observed player minutes. Earlier data, models and results stay unchanged.

| Model | Learned NBA-player ID | Teammate attention | Opponent cross-attention |
|---|---:|---|---|
| `mlp_32` | 32D | No | No |
| `mlp_128` | 128D | No | No |
| `set_128` | 128D | Yes | No |
| `cross_128` | 128D | Yes | Yes |

The fresh 32D MLP is a **width-matched control**. Every model uses a shared
player MLP with 128 hidden/state dimensions and the same comparison head;
32D versus 128D MLP differs only in identity-table width and its corresponding
encoder input width. This differs from the earlier compact 32D MLP.

## Player minutes throughout the network

For each player, `share = actual_player_minutes / sum_team_player_minutes`.
Minutes enter in three places:

1. **Player input:** 507 fixed features + 32D/128D learned identity + one share.
   The shared encoder is `(507+ID+1) → 128 → 128`, ReLU.
2. **Attention key prior:** every self/cross attention head uses
   `softmax(QK / sqrt(32) + log(key_share))`. Equal feature-based logits produce
   attention exactly proportional to key minutes. Zero-minute keys are excluded;
   padded queries produce zero states.
3. **Exact final pooling:** `sum_i(share_i * contextualized_state_i)`. No learned
   pooling replaces the requested minute weights.

Unknown player ID zero has no learned identity contribution and retains the
fixed statistics path. IDs are fitted on training players only and reused across
games, teams and seasons. Padding is masked before the player encoder. Roster
permutations and changing minutes to seconds leave predictions unchanged.

Set attention has one shared block across both teams, with 4 heads, 128D states,
a 256D feed-forward layer, layer norms, residuals and dropout 0.1. Cross-attention
adds one shared opponent block after teammate attention. Both teams read the
same pre-cross opponent states, rather than sequentially updated states.
There are no positional encodings or observed co-play/matchup matrix inputs.
Full-game minutes describe roster exposure, not actual player-pair overlap.

Team summaries feed the shared forward/reverse comparison MLP
`[home, away, difference, product] → 128 → 64 → 1`, with head dropout 0.25 and
a learned home bias. The sigmoid predicts final home-win probability, including
overtime. There are no tied final games, count heads or auxiliary point losses.
Embedding L2 is zero, so the optimized objective is BCE only.

## Matched experiment

The same six-season, fixed shuffled whole-game partition is reused:
**5,393 train / 1,144 dev / 1,159 test games**, split seed 42. Normalization is
the saved state fitted on unique training profiles only. Each of four models
runs with initialization seeds **42,43,44**, giving **12 fits**. The 128D variants
share initial embedding, player encoder and comparison-head parameters within
each seed; attention adds its own parameters.

Training keeps Adam 0.001, batch size 64, fixed order, maximum 150 epochs,
patience 20 and min_delta 0.0001. Checkpoints minimize dev BCE; mean dev BCE
across training seeds selects the architecture. All twelve checkpoints are
frozen and hashed before final test labels are opened. Test accuracy does not
select architectures or checkpoints.

These are **retrospective** results: season-final statistics and observed
full-game minutes are unavailable before tipoff. No pregame forecasting claim
is made. The fixed test cohort has been used in previous exploratory studies.
Bootstrap intervals condition on fitted models and exclude full training and
model-selection uncertainty; comparisons are not multiplicity-adjusted.

## Run and outputs

```bash
MPLCONFIGDIR=/tmp/whole_game_attention128_mpl .venv/bin/python -m unittest discover \
  -s experiments/whole_game_attention128/tests -v

MPLCONFIGDIR=/tmp/whole_game_attention128_mpl .venv/bin/python -u \
  -m experiments.whole_game_attention128.run
```

Four workers train one model family each, using two TensorFlow threads per
worker. `--sequential` uses one process. `--no-test` keeps tests pending and can
later resume with test evaluation enabled. Identical completed matrices resume;
incompatible configurations, training inputs, vocabularies or changed frozen
checkpoints are rejected, and partial fits are preserved.

Output root: `outputs/shuffled_bce_128/`. Per-fit artifacts include `best.keras`,
initial vectors, NBA-ID vocabulary, model/input configuration hashes, copied
preprocessing, training history, outcome predictions and dev identity
masking/permutation diagnostics. The matrix records frozen checkpoint hashes.
Reports include `RESULTS.md`, `CI.json`, `comparison.csv`, `overview.png` and
`learning_curves.png`.

## Completed experiment

All twelve fits and locked test evaluations completed. The table averages the
three training seeds on the same test games; ± values are sample seed SD.

| Model | Mean dev BCE | Mean test BCE | Test accuracy |
|---|---:|---:|---:|
| 32D width-matched MLP control | **0.592570** | 0.589892 | 69.08% ± 1.00 pp |
| 128D MLP | 0.594001 | **0.588833** | 69.49% ± 0.73 pp |
| 128D teammate set attention | 0.595857 | 0.596970 | 69.63% ± 0.17 pp |
| 128D teammate + opponent cross-attention | 0.592995 | 0.593370 | 69.00% ± 0.53 pp |

Mean dev BCE selects the 32D width control, rather than the model with the
highest test accuracy. Increasing identity width from 32 to 128 changes test
BCE by −0.001059 (paired game-bootstrap 95% interval −0.004256 to +0.002013)
and accuracy by +0.403 pp (−0.374 to +1.122 pp). These intervals include no
improvement. Set attention has worse test BCE than the 128D MLP (+0.008137,
interval +0.000517 to +0.015183); cross-attention shows no clear advantage over
either set attention or the 128D MLP. These exploratory intervals condition on
fitted models and are not adjusted for multiple comparisons.

The prior **compact** 32D BCE model averaged 69.83% accuracy and 0.582059 BCE
on these same test games. The new architectures did not surpass those measured
means. The compact-to-wide comparison changes layer widths and the explicit
minute-share feature, so it does not isolate embedding size.

Dev checkpoint minima occurred at epochs 2–3, while continued fitting lowered
training BCE and worsened dev BCE. Larger vector norms did not establish useful
player information: masking IDs slightly improves dev BCE in every family
(changes −0.000459 to −0.000970). The learned identities provide no demonstrated
incremental predictive benefit here. This finding does not rule out other
regularization/training settings or time-aware representations.

See [full results](outputs/shuffled_bce_128/RESULTS.md),
[paired effects](outputs/shuffled_bce_128/CI.json), and
[learning curves](outputs/shuffled_bce_128/learning_curves.png).
