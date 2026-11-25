# CS230 NBA lineup modeling demo

This standalone CPU demo prepares NBA game data, trains three Keras models, and shows how
they score a completed game. Copy this directory anywhere and start with the
[offline fixture](#offline-fixture). Actual lineup stints supply on-court overlap, and
each split assigns whole games.

| Model ID | Model | Purpose |
| --- | --- | --- |
| `ridge` | Linear ridge regression | Establish what minute-weighted player profiles explain by themselves. |
| `coplay_attention` | Teammate self-attention and opponent cross-attention | Measure what the standalone model learns from actual player overlap. |
| `ridge_coplay_attention` | Frozen ridge with a learned co-play attention correction | Measure whether the same attention architecture improves a strong, fixed baseline. |

All three models use the **507 player features available at the start of each game season**. The features come from the previous regular season and stay fixed through the current regular season and playoffs. Results still describe completed games because the models use actual player minutes and, for the attention models, observed lineup overlap. Label results and web-app examples accordingly.

## 1. Download, load, and prepare exactly nine seasons

Use games from **2017–18 through 2025–26**, inclusive, with the regular season and playoffs. Collect a separate set of **nine regular-season profile snapshots from 2016–17 through 2024–25**. For example, both 2017–18 regular-season and playoff games use 2016–17 regular-season profiles. Define the game seasons and their profile season mapping once and share the definition between download and preparation. The default raw directory is `data/raw_9seasons/`, with `--raw-dir` for the same inputs stored elsewhere. Check the required local files, season and phase coverage in the actual game, stint, and box-score inputs, and the prior profile seasons before preparing tensors.

| Raw file | Role |
| --- | --- |
| `profiles/profiles.parquet`, `profiles/feature_manifest.json` | Prior regular-season profiles and the source feature definitions. |
| `stints/discovered_games.parquet`, `stints/nba_games.parquet` | Game inventory, canonical dates and metadata, and play-by-play final scores. |
| `stints/nba_5v5_stints.parquet` | Clock intervals and the five players on each side. |
| `boxscores/player_game_games.parquet`, `boxscores/player_game_stats.parquet` | Game metadata, player points, and official individual minutes. |

The downloader runs `profiles`, `stints`, then `boxscores`. Each stage preserves the
reference query parameters, ID and clock conventions, schemas, and resumable caches.
Use `--stage` to retry one stage. With an existing snapshot, start directly with offline
preparation.

```bash
python -m nba_lineup_demo download --raw-dir data/raw_9seasons
# Retry a stage with the same local caches.
python -m nba_lineup_demo download --raw-dir data/raw_9seasons --stage stints
```

The stint stage records documented source rotation defects in an optional exclusion report.
The all-stage command continues to box scores for usable canonical games. Retrieval failures
remain retryable and produce a nonzero exit while acquisition gaps remain.

Implement preparation as a short, explicit pipeline:

1. **Build one eligible game cohort.** Join on canonical string game IDs and check dates, season phases, teams, and final scores. Use the play-by-play final for a missing score field in an available box-score game record, and verify summed player points against the final. Record conflicting or invalid games with reasons. Track missing game inputs as acquisition gaps unless an available source report documents an exclusion. Remove zero-minute roster rows and order active players by player ID. Labels are final home points minus away points and the indicator that this margin is positive. Include overtime.
2. **Reconstruct actual rotations.** Use every positive-duration stint, including very short stints. Each interval adds its duration in seconds to every on-court teammate and opponent pair. Verify a contiguous full-game clock, distinct five-player lineups from the rosters, and reconstructed player exposure within the reference tolerance of 0.6 seconds from official minutes. Record games with incomplete or invalid rotations in the exclusion report. Use the same eligible games for all three models.
3. **Join and clean profiles.** For each active player, look up `(previous_game_season, 'Regular Season', player_id)` and use the ordered 507 columns in the demo’s checked-in `feature_plan.json`. Copy the existing profile cleaning rules into the demo for source units, invalid values, and minimum exposure for rate features (30 minutes). Keep players with missing prior-season rows, including rookies, in their actual roster slots. Impute their missing inputs with the training-fitted preprocessor and use the existing `has_season_profile=0` and `season_stats_missing_fraction=1` features. Report profile coverage by active roster slots and minute share.
4. **Split and normalize.** Default to a single shuffled split of whole eligible games. Order games by date and ID, then use the reference permutation with seed 42. For `N` eligible games, allocate `round(N × 2743/3914)` to train, `round(N × 582/3914)` to validation, and the remainder to test. For the secondary chronological mode, train through **2025-11-07**, validate from **2025-11-08** through **2026-01-30**, and test from **2026-01-31** through the end of the cohort. Keep each date intact in chronological mode. For each partition assignment, fit 0.5th/99.5th percentile clipping, mean imputation, and standardization on distinct prior regular-season profile keys matched to training rosters. Share that fit across the three models and hybrid folds. Preserve binary features and the bounded missing-feature fraction. Freeze the preprocessing for validation, test, and inference.
5. **Write aligned inputs and a small audit.** Use one prepared file per partition, a game/roster index, a frozen preprocessor, and a manifest with feature order, shapes, the game-to-profile season mapping, profile coverage, season/phase counts, split strategy, seed or cutoffs, actual counts and date ranges, acquisition gaps, and exclusions. Choose the padded roster width `P` from the eligible cohort and persist it. Zero-pad features, minutes, and overlap together. Per-team weights are each player’s official minutes divided by the sum of that team’s official minutes.

| Named model input | Shape | Meaning |
| --- | --- | --- |
| `home`, `away` | `[B, P, 507]` | Ordered, normalized prior regular-season player profiles. |
| `home_weights`, `away_weights` | `[B, P]` | Individual minute shares. Zero identifies padding. |
| `home_coplay`, `away_coplay` | `[B, P, P]` | Symmetric teammate overlap in seconds. The diagonal is each player’s on-court exposure. |
| `cross_coplay` | `[B, P, P]` | Cross-team overlap in seconds, indexed by home player then away player. Transpose for the reverse direction. |

## 2. Three Keras models

Use Keras 3 with the TensorFlow backend. Share the co-play backbone between the standalone and hybrid builders, and keep data preparation separate from training and inference. Name the layers so their outputs are easy to inspect. Split the attention layer, backbone, and model builders into files where this makes the code easier to read. The training paths should use the standard Keras APIs.

### Ridge baseline

Compute the minute-weighted profile of each team and take the home-minus-away difference, $d=\sum_i w_{H,i}x_{H,i}-\sum_j w_{A,j}x_{A,j}$. Fit the final margin $\widehat m=\beta^{\mathsf T}d+b$ by minimizing mean squared margin error plus $0.1\lVert\beta\rVert_2^2$, with an unpenalized intercept. Solve in float64 and load the fitted coefficients into a fixed Keras layer. Use the sign of the margin for the winner and the hybrid’s training-only positive scale $s$ for comparable probabilities, $\sigma(s\widehat m)$.

### Standalone co-play attention

1. Project the 507 features to 32 channels with the same linear layer for every player. Apply one shared teammate block to both teams, then one shared opponent block in both directions. Both directions read the same states from the teammate block.
2. Use four heads of eight channels, attention and feed-forward dropout of 0.10, and a `32 → 64 → 32` feed-forward network with ReLU. Each block applies residual connections and layer normalization (`epsilon=1e-5`). For an observed pair, add $\log(T_{ij}/\sum_k T_{ik})$ to the learned dot-product score $q_i^{\mathsf T} k_j/\sqrt{8}$ before softmax. Use a Keras layer that can add this real-valued prior. Mask zero-overlap pairs and padding, and handle padded query rows without producing NaNs. Zero the resulting padded states.
3. Pool each team with exact individual minute shares. Let $h,a$ be the pooled team vectors, and let $g(h,a)$ score their concatenation with their difference and coordinatewise product. Use a shared `128 → 64 → 32 → 1` scorer with ReLU and 0.25 dropout after each hidden layer. The home-win logit is $g(h,a)-g(a,h)+b_{\mathrm{home}}$. Initialize the standalone home bias from training home-win log odds.

### Ridge plus co-play attention

Use the same backbone to learn a logit correction $r(x)$. Train against the total logit $s\widehat m+r(x)$. Initialize the correction’s output layer and home bias at zero, so the hybrid begins at the ridge prediction. Freeze the ridge coefficients, intercept, and positive scale.

Create training offsets with five reproducible folds of **training games**. Fit ridge on four folds and score the fifth, then fit $s$ by win log loss on the resulting out-of-fold margins, with zero calibration intercept. Validation, test, and export use ridge fitted on the full training partition. The exported hybrid computes its own ridge offset from the game inputs.

### Compile and evaluate

Compile both neural models with Adam (`0.001`) and `BinaryCrossentropy(from_logits=True)`. Apply the sigmoid when producing win probabilities. Start with the reference settings of seed 42, batch size 64, up to 150 epochs, and validation log loss for checkpoint selection with patience 20 and minimum improvement `0.0001`. Fit ridge with the closed-form solve. Save training and validation curves for the neural models, and freeze the selected artifacts before the final test evaluation.

Report winner accuracy and win log loss for all three models on the same test game IDs. Use the reference rule, which predicts a home win when the probability is strictly above 0.5. Report ridge margin mean absolute error in points. If reporting margin error for neural models, fit the logit-to-margin conversion on validation only and label the converted values separately. Save run settings, the winning epoch, and per-game predictions alongside the summary.

The earlier five-season experiment used prior regular-season profiles and actual rotations. Its chronological results below are means across three runs on the same 589 test games. The standalone model led both metrics on that split. Measure the new nine-season results on the primary shuffled split.

| Model | Five-season winner accuracy | Five-season log loss |
| --- | ---: | ---: |
| Ridge | 71.82% | 0.5889 |
| Co-play attention | 75.66% | 0.5218 |
| Ridge plus co-play attention | 74.08% | 0.5276 |

## 3. Make one game inspectable and exportable

- **TensorBoard.** The training command logs loss and accuracy by epoch and saves loss plots and metrics. Debug mode adds eager finite checks, weight histograms, and optional batch profiling. Use a separate output directory for each run. [TensorBoard callback](https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/TensorBoard)
- **Single-game inspection.** Given a prepared game ID, show roster order, raw minutes and shares, the chosen player’s cleaned features before and after normalization, the three overlap matrices, and the prediction. For attention, also show learned dot-product scores, the overlap prior, final per-head attention before dropout, and pooled team vectors. For the hybrid, show the base ridge and correction logits. Describe attention weights as routing information for a head and query. Report separate evidence for any claim about a player’s effect on the result.
- **Web-app inference.** Save one `.keras` model per architecture using registered custom layers, plus the preprocessing and input-schema metadata. Provide a Python callable and one prediction command that load the bundle and return JSON for one game. The raw caller supplies the game season, roster, available prior regular-season profiles, minutes and, where applicable, overlaps aligned to that roster. Check the season and phase of supplied profiles and apply the same missing-profile handling and frozen preprocessing as preparation. A separate entry point scores already normalized tensors using the bundle schema. Return a model ID, home-win probability and predicted winner, plus the ridge margin, the standalone logit, or the hybrid’s base, correction, and total logits as appropriate. The app can load the bundle once on its Python backend and reuse it across requests. [Keras model saving](https://keras.io/guides/serialization_and_saving/)

## 4. Project layout and commands

Keep one importable package and one dependency file. Organize the code around downloading, preparing inputs, defining models, training, and loading a trained model. Use one CLI entry point that delegates to functions with clear names and explicit inputs and outputs. Put shared rules and data contracts in one place. Group direct loaders by input or stage, and place required checks where the data is loaded, prepared, or passed to inference. Keep helpers close to the work they support. Keep file reads and writes at the boundaries, and keep the basketball and model calculations easy to find. Use module docstrings or short comments for details such as clock units and roster matrix axes. The layout below is a starting point. Split files when they have separate responsibilities and keep closely related code together.

```text
project_demo/
  .gitignore              # local raw data, caches, models, logs, and LaTeX intermediates
  README.md
  requirements.txt
  nba_lineup_demo/
    __init__.py
    __main__.py           # download, prepare, train, evaluate, inspect, predict
    seasons.py            # game seasons and prior-profile mapping
    download/
      catalog.py          # profile query definitions
      profiles.py         # prior regular-season profile collection
      stints.py           # discovery, play-by-play, and rotations
      boxscores.py        # official player minutes and points
    data/
      prepare.py          # local loading, cohort validation, and split assembly
      overlap.py          # reconstruct on-court pair seconds
      profiles.py         # profile cleaning and fit/transform
      feature_plan.json   # ordered 507-feature contract
    models/
      ridge.py
      coplay.py           # shared backbone and two attention builders
      attention.py        # custom weighted attention layer
    train.py
    evaluate.py
    inspect.py
    inference.py
  docs/                   # three LaTeX sources and three compiled PDFs
  tests/                  # small synthetic fixture and behavior checks
```

Run these commands from the standalone demo root. The pinned CPU dependencies were
installed and tested with CPython 3.13.13 on Apple Silicon.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nba_lineup_demo --help
```

### Offline fixture

```bash
python -m unittest discover -s tests
python -m tests.fixtures --output-dir artifacts/fixture
python -m nba_lineup_demo prepare --raw-dir artifacts/fixture/raw_9seasons --output-dir artifacts/fixture/data
python -m nba_lineup_demo train --model all --epochs 2 --debug --profile-batch 1 1 --data-dir artifacts/fixture/data --output-dir artifacts/fixture/run
python -m nba_lineup_demo evaluate --run-dir artifacts/fixture/run --split test
python -m nba_lineup_demo inspect --run-dir artifacts/fixture/run --model coplay_attention --game-id 0000000001
python -m nba_lineup_demo predict --bundle artifacts/fixture/run/coplay_attention --input artifacts/fixture/game.json
```

To reuse a model in Python, load it once with `nba_lineup_demo.inference.load_bundle`.
Use `bundle.predict_raw(game)` with the input form in the generated `game.json` or
`bundle.predict_prepared(inputs)` with already normalized inputs. The prediction CLI uses
`--prepared` for the latter.

### NBA snapshot

After the data coverage check passes, train and evaluate against the prepared assignment.

```bash
python -m nba_lineup_demo prepare --raw-dir data/raw_9seasons --output-dir artifacts/data
python -m nba_lineup_demo train --model all --data-dir artifacts/data --output-dir artifacts/run
python -m nba_lineup_demo evaluate --run-dir artifacts/run --split test
python -m nba_lineup_demo inspect --run-dir artifacts/run --model coplay_attention --game-id GAME_ID
python -m nba_lineup_demo predict --bundle artifacts/run/coplay_attention --input game.json
tensorboard --logdir artifacts/run
```

To prepare the secondary chronological split, add `--split-strategy chronological` to `prepare` and use a separate output directory.

## 5. Architecture PDFs and handoff checks

The [ridge](docs/ridge.pdf), [co-play attention](docs/coplay_attention.pdf), and
[hybrid](docs/ridge_coplay_attention.pdf) PDFs show the inputs, tensor shapes, computations,
and a worked example for each architecture. Build their LaTeX sources with TikZ and `latexmk`.

```bash
cd docs
latexmk -pdf ridge.tex coplay_attention.tex ridge_coplay_attention.tex
```

- Verify standalone operation by copying the demo to a directory outside the original checkout. Install from the demo’s own dependency file and run the CLI and a small CPU smoke test there with a synthetic fixture. Exercise the downloader stages with cached fixtures and verify that preparation accepts their raw output. The only external data dependency for a full run is the nine-season NBA snapshot, obtained with the bundled downloaders or supplied locally.
- A fixed fixture verifies that regular-season and playoff games both select the same prior regular-season snapshot, and that a player with a missing profile retains their roster slot and minute weight. It also verifies overlap seconds and matrix alignment, repeatable whole-game shuffling, the secondary chronological date boundaries, training-only normalization, the reference ridge solve, player permutation invariance, masked pairs and padding, and zero-initialized hybrid agreement with ridge. Permutations must reorder both axes of the corresponding overlap matrices.
- All three `.keras` bundles load in a fresh Python process with Keras safe mode enabled and match predictions before export within a documented tolerance. A single-game example runs through the JSON inference and inspection paths, and results explain where raw data came from and how exclusions were handled.
- Run the final shuffled nine-season comparison once required coverage is verified and acquisition gaps are resolved. If acquisition is incomplete at handoff, document the missing inputs and include the smoke-test results separately.

## 6. Verification results

The copied-directory CPU run used CPython 3.13.13 on Apple Silicon with a fresh virtual
environment installed from this directory's requirements. All 16 tests passed, including
cached acquisition, offline preparation, both split modes, checkpoint loading, and
single-game inspection and inference. The synthetic fixture split had 15 training games,
3 validation games, and 3 test games. The two-epoch debug run produced loss and accuracy
scalars, weight histograms, and a first-batch profile for each attention model.

| Model | Synthetic test accuracy | Win log loss | Max probability delta | Max score delta |
| --- | ---: | ---: | ---: | ---: |
| `ridge` | 3/3 | 0.265791 | 0 | 0 |
| `coplay_attention` | 3/3 | 0.276985 | 0 | 0 |
| `ridge_coplay_attention` | 3/3 | 0.265889 | 0 | 0 |

Ridge margin MAE was 7.063395 points on the fixture. The attention checkpoints selected
epochs 1 and 2 respectively. All three bundle comparisons agreed on the winner exactly.
The table takes the maximum absolute deltas across fresh-process safe reload versus
pre-export and raw versus prepared inference. The checks use probability absolute
tolerance `1e-6` and score absolute and relative tolerances of `1e-6`.
The three LaTeX PDFs were compiled and their rendered pages were reviewed.

### NBA snapshot status

On November 24, 2026, preflight checked the source checkout's
`project/data/raw_9seasons/` snapshot. The canonical game and stint tables still lacked
2018–19 playoffs and both phases of 2019–20. The box-score game and player tables lacked
both phases from 2017–18 through 2019–20. The collector was still writing game inputs.
Preparation reported the missing coverage before writing partitions. The full shuffled
nine-season comparison is pending that coverage.

### Development references

These paths identify the reference code in the original checkout. The standalone demo runs
with its own package, resources, and installed dependencies.

- `experiments/whole_game_shuffled/prepare_six_seasons.py` for the eligible game cohort and split proportions, and `experiments/whole_game_shuffled/prepare.py` for the permutation. See `experiments/whole_game_coplay_decline/profile_only_data.py` for the opening-profile lookup with actual rotations. The prior five-season results are in `experiments/whole_game_coplay_decline/outputs/profile_only/RESULTS.md`.
- `whole_game/data_engineering/coplay.py` for overlap reconstruction and `whole_game/models/coplay.py` for the attention architecture.
- `experiments/whole_game_training_seasons/ridge_residual.py` for the hybrid’s out-of-fold training.
- `project/download/` for the collectors, query catalogue, and raw table writers.
- `project/data/feature_plan.json` and `project/data_pipeline/features.py` for the 507-column layout and profile cleaning rules.
