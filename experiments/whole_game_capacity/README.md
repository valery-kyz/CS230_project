# How much capacity does co-play attention need?

This experiment asks whether the demo's ridge + co-play model benefits from a wider player representation, larger attention heads, an extra nonlinear layer, or a change to either attention skip connection. The target is the home win probability for a completed NBA game. Players have preseason profiles, but their minutes and their time on court together come from the game itself.

In the initial comparison across three historical season openings (857 games), the original ridge + co-play model had the lowest equal-season mean log loss (0.5357). The standalone ensemble had the highest mean winner accuracy (71.54%). Applying tanh to teammate queries and keys reduced the mean top teammate weight to 30.65–34.11% across seasons, with 0.5536 mean log loss. [Expanding-window results and frozen confirmation protocol](OPENING_FOLDS.md)

Adding a second dense layer to the teammate key while retaining tanh lowered mean log loss to **0.5352** on the same openings. It matched the original hybrid’s **607 correct picks out of 857** while reducing the mean largest teammate weight from **97.01% to 31.07%**. Among the seven combinations, deepening the query alone with tanh had the lowest observed mean log loss (**0.5307**) and picked **618** winners. [All seven combinations, paired comparisons and per-head example](OPENING_TANH.md)

With strictly prior-season profiles in training and validation, the original ridge + co-play model picked 184 winners (0.5819 log loss) on the first 286 games of 2026–27, the two-layer query with tanh picked 183 (0.6106), and ridge alone picked 180 (0.6185). The mean largest teammate weight was 32.25% for the query model and 98.66% for the original. [2026–27 results by 90-game block](TANH_QUERY_2026_27.md)

The demo’s season-end fallback supplied every missing historical profile on this split, covering 10.47% of training minutes and 12.10% of validation minutes. The in-progress 2026–27 evaluation used the available 2025–26 regular-season profiles for both comparison groups. [Matched fallback refits and 2026–27 results](MIDSEASON_FALLBACK.md)

With missing profiles estimated from earlier games in the same season, the two-layer query model with tanh picked 194 of the 286 winners in 2026–27 (67.83%, 0.5620 log loss), the original hybrid picked 186, and ridge picked 179. Across the three earlier season openings the same query model picked 613 of 857 winners and averaged 0.5229 log loss. [Season-to-date method, matched comparisons and per-season results](OPENING_ASOF.md)

With ridge fitted and calibrated on expanding time windows inside training, the two-layer query model picked 197 of the same 286 winners (68.88%, 0.5925 log loss). The original hybrid picked 185 (64.69%, 0.5830) and ridge picked 179 (62.59%, 0.6114). Across the three earlier openings, the original hybrid picked 610 of 857 winners and the query model picked 607. [Chronological ridge results and matched shuffled controls](OPENING_FORWARD_RIDGE.md)

Reducing the two-layer query model’s Adam learning rate from 0.001 to 0.0003 reduced epoch-to-epoch changes in validation loss on all four splits. On the 2026–27 opening, winner accuracy fell from 68.88% to 64.34% and log loss rose from 0.5925 to 0.6465. [Learning rate comparison and training curves](OPENING_TANH_LEARNING_RATE.md)

At learning rate 0.001, batch 32 produced the lowest mean best validation loss across the three historical splits. Batch 64 produced the lowest mean opening log loss. Reducing scorer dropout from 25% to 10% at batch 64 improved historical validation loss and increased mean opening log loss from 0.5584 to 0.5791. [Batch-size comparison](OPENING_TANH_BATCH.md) · [Scorer dropout comparison](OPENING_SCORER_DROPOUT.md)

On the 2026–27 opening, the original model assigned an average of 98.75% to its highest-weight teammate. L2 on the query and key kernels reduced this to 96.95%. L2 applied directly to each attention row reduced the average to 92.92% at coefficient 0.01 and 41.98% at 0.05. [Winner predictions, score diagnostics, and per-head heatmaps](OPENING_QK_L2.md)

On the original demo splits (seeds 42–44), the current demo had the highest mean test accuracy (**72.99%**) and the lowest mean test log loss (**0.5136**) among the seven individually trained architectures. Four 16-channel attention heads came closest on accuracy at **72.82%**, a difference of three correct picks across 1,770 game predictions. The deeper block MLP led on validation accuracy (**74.51%**) and fell to **71.30%** on test. [Matched scores, individual seeds, uncertainty intervals and split definitions](DEMO_CANDIDATES.md)

On the same games, joint training with a LeakyReLU scorer reached **72.43%** test accuracy with wider heads and **71.58%** with the deeper block MLP. Averaging the predictions of the separate wider-head and LeakyReLU models reached **73.22%** and **0.5113** log loss. Its four extra correct picks over the demo gave an estimated accuracy advantage of 0.23 percentage points (paired 95% interval −1.02 to +1.54). [Joint models, blends and paired comparisons](DEMO_COMBINATIONS.md)

On three new random splits (seeds 45–47), the previously selected wider-head and LeakyReLU blend again improved on the refitted demo. It picked 14 more winners across 1,770 predictions, improving test accuracy from **71.69% to 72.49%** and log loss from **0.5155 to 0.5081**. Its paired 95% accuracy interval was −0.46 to +2.04 percentage points. The deeper-MLP and LeakyReLU blend recorded the highest accuracy (**72.60%**), two more correct picks than the primary blend. [New splits and results by seed](NEW_SPLITS.md)

On random splits across all nine seasons with strict prior-season profiles, the nonlinear player encoder (507 → 64 → 32) had the lowest mean validation log loss, **0.5375**, compared with **0.5508** for the demo architecture trained on those same inputs. Widening only the four attention heads from 8 to 16 channels reached **0.5399** with 52,098 trainable parameters. Removing the teammate skip increased loss to **0.5632**. The top two models' paired interval includes zero, so the ordering at the top is uncertain. [Full results, per-split metrics and matchup diagnostics](RESULTS.md)

On the midseason chronological split, widening each of the four heads from 8 to 32 dimensions raised validation log loss from 0.4925 to 0.5020. On the 286 games from 2026–27 the wider hybrid picked two additional winners, and its mean largest teammate weight rose from 98.66% to 99.30%. [Chronological head-width comparison](HEAD_WIDTH.md)

Adding a second dense layer to the teammate key gained eight correct picks on the 286 later-season games after chronological training. The original hybrid had lower chronological validation loss and lower mean historical test loss on the three shuffled splits. Applying tanh to teammate queries and keys reduced the mean largest teammate weight to about one third across all evaluation sets. [Prediction and attention comparisons for nonlinear projections](TEAMMATE_PROJECTIONS.md)

## Transfer to the standalone attention model

The [midseason chronological comparison](MIDSEASON.md) fits the ridge hybrid and both standalone ensemble members through January 22, 2026. It reports winner prediction and per-head attention sharpness on two later test periods, alongside the [earlier season-boundary ensemble](CHRONOLOGICAL.md).

On three matched splits, averaging two independent fits of the original standalone architecture lowered historical test log loss from 0.5221 to 0.5093 and later-season log loss from 0.5839 to 0.5756. The wider-head and LeakyReLU pair scored 0.5094 and 0.5833 on those sets. Both ensembles average win probabilities. The exported two-standard-model predictor for the app's split is at `artifacts/standalone/two_standard/seed_42/model.keras`. It accepts the standalone model's existing seven game tensors. [Paired comparisons, uncertainty and reproduction commands](STANDALONE.md)

## Random splits and fitting

Each seed (42, 43, 44) shuffles all 11,439 eligible games from 2017–18 through 2025–26. The project's standard shuffled proportions give 8,017 training games, 1,701 validation games, and 1,721 test games per seed. All nine seasons appear in each partition. Every variant uses the same assignment as its control for that seed. A game can occupy a different partition for another seed. This setup measures performance on randomly held-out games from the same seasons.

Every player has 507 input features from the previous regular season. Missing profiles pass through the demo's missing-value preprocessing. Preparation fits normalization and imputation on distinct training profiles for each split. The ridge model uses minute-weighted team profiles and predicts point margin. Five-fold out-of-fold ridge margins and a probability scale fitted on those training predictions give the neural correction its training offsets. The exported model uses a frozen ridge refitted on the full training split.

For each seed, all ten models use Adam at 0.001, a batch size of 64, attention and feed-forward dropout of 0.10, and scorer dropout of 0.25. Training runs up to 150 epochs with a patience of 20 and an early-stopping minimum improvement of 0.0001. The lowest validation log loss selects the checkpoint, including the initial zero-correction model. Architecture ranking uses mean validation log loss over the three fits. The runner scores validation games only.

## Architectures

Each attention head learns its own query, key, and value projections from the **full player vector**. Its channels can encode information from any input feature, and heads can use overlapping information. At baseline, both the teammate and opponent blocks have four heads with eight channels apiece. A shared scorer compares the minute-weighted team representations in both directions.

| ID | Change from the demo | Player width | Heads × channels | Hidden widths in each attention block's feed-forward network | Trainable parameters |
|---|---|---:|---:|---|---:|
| 0 | Demo control | 32 | 4 × 8 | 64 | 43,714 |
| 1 | Widen the player vector and attention | 64 | 4 × 16 | 64 | 101,506 |
| 2 | Widen attention only, project its output back to 32 | 32 | 4 × 16 | 64 | 52,098 |
| 3 | Split the 64 attention channels across eight heads | 64 | 8 × 8 | 64 | 101,506 |
| 4 | Use a nonlinear player encoder, 507 → 64 → 32, with ReLU after 64 | 32 | 4 × 8 | 64 | 62,050 |
| 5 | Widen the hidden layer in both blocks | 32 | 4 × 8 | 128 | 52,034 |
| 6 | Add a second hidden layer in both blocks at nearly the control's parameter count | 32 | 4 × 8 | 40, 40 | 43,874 |
| 7 | Use LeakyReLU with slope 0.01 in both scorer hidden layers | 32 | 4 × 8 | 64 | 43,714 |
| 8a | Remove the teammate attention skip | 32 | 4 × 8 | 64 | 43,714 |
| 8b | Remove the opponent attention skip | 32 | 4 × 8 | 64 | 43,714 |

Compare 2 against 0 for the effect of increasing channels per head at fixed player width. Compare 1 against 2 for a wider player representation at fixed attention width. Compare 1 against 3 for four larger heads versus eight smaller heads at equal parameter count. Both skip experiments retain the feed-forward residuals and the ridge offset. Removing a skip changes the input to the attention layer normalization from the player vector plus the update to the update alone.

## Reproduce the study

Run from the repository root with the project's Python environment and the nine-season raw snapshot in `project/data/raw_9seasons`.

```bash
export PYTHONPATH=project_demo
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m experiments.whole_game_capacity.prepare
.venv/bin/python -m experiments.whole_game_capacity.run
.venv/bin/python -m experiments.whole_game_capacity.analyze \
  --json experiments/whole_game_capacity/artifacts/analysis.json \
  --report experiments/whole_game_capacity/RESULTS.md
```

To fit a subset, pass options such as `--seeds 42 --variants 0 2` to the training command. Different seeds can run in parallel. Completed fits are reusable, and each finished directory in `artifacts/variant_<id>/seed_<seed>/` contains the saved model, validation predictions, selected epoch, and training history. The preparation step checks game membership, alignment, profile timing, and preprocessing for every split.

To compare the nonlinear encoder with the selected project demo, use the archived opening-profile-with-fallback datasets and saved hybrid predictions. These commands fit one fresh encoder per seed, select its checkpoint on validation loss, then pair the predictions on the original validation and test games. [Matched demo comparison](DEMO_COMPARISON.md)

```bash
.venv/bin/python -m experiments.whole_game_capacity.demo_run
.venv/bin/python -m experiments.whole_game_capacity.demo_report
```

The expanded comparison includes every challenger in the top five from the earlier study by either validation accuracy or validation log loss. It reuses the matched nonlinear encoder and fits the other five challengers on the demo splits. [Matched candidate results and split definitions](DEMO_CANDIDATES.md)

```bash
.venv/bin/python -m experiments.whole_game_capacity.demo_run --variants 4 3 2 8b 7 6
.venv/bin/python -m experiments.whole_game_capacity.demo_candidates_report
```

The combination runs train one model with both changes on each demo split. Variant `2+7` widens the four attention heads to 16 channels and uses LeakyReLU in the scorer. Variant `6+7` uses two 40-unit hidden layers per block and the same scorer activation. Both keep the 32-dimensional player representation and both attention skip connections. The report compares each joint fit with the demo, its individual changes, and a 50/50 average of the two single models’ predicted probabilities. [Combination results](DEMO_COMBINATIONS.md)

```bash
.venv/bin/python -m experiments.whole_game_capacity.demo_run --variants 2+7 6+7 --seeds 42 43 44
.venv/bin/python -m experiments.whole_game_capacity.demo_combinations_report
```

The split replication fits the demo and five architectures from scratch on seeds 45–47. The main comparison is the previously selected equal-weight average of the wider-head and LeakyReLU models against the demo. The report also scores the deeper-MLP blend, the individual models and the jointly trained wider-head + LeakyReLU model. [Results on new random splits](NEW_SPLITS.md)

```bash
.venv/bin/python -m experiments.whole_game_capacity.prepare_demo_splits
for seed in 45 46 47; do
  for variant in 0 2 7 3 6 2+7; do
    .venv/bin/python -m experiments.whole_game_capacity.fit_demo_splits --seed "$seed" --variant "$variant"
  done
done
.venv/bin/python -m experiments.whole_game_capacity.new_splits_report
```
