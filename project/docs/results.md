# Reference results

These are migrated **existing seed-42 checkpoints**, not new experiments. The standalone networks reproduce all saved train/dev logits exactly with the original prediction batch sizes.

| Model | Train / dev / test examples | Dev accuracy | Constant accuracy | Dev BCE |
|---|---|---:|---:|---:|
| Whole-game MLP | 2,743 / 582 / 589 games | 70.27% | 53.95% | 0.590367 |
| Stint MLP | 42,346 / 9,360 / 9,330 stints | 56.01% | 50.67% | 0.684182 |

The constant model always emits the training home-win frequency. The two neural models solve different tasks; their accuracies are not directly comparable. Whole-game results use the previously matched comparison cohort. Stints span 2,753 / 586 / 591 games.

The whole-game checkpoint's **previously reported** test accuracy is 76.57%, BCE 0.504519. It was copied without a new test evaluation. The fixed epoch-15 stint checkpoint has now been evaluated on 9,330 test stints from 591 games: **55.71% accuracy**, BCE **0.681610**. Its constant baseline reaches 50.69% accuracy. No retraining or checkpoint changes were made. Neither result establishes performance on future games: the inputs include same-season final statistics.

Checkpoints were selected at epochs 8 (whole game) and 15 (stints), using dev BCE. Both improve over the constant baseline, while the stint signal remains modest. These are reference runs, not confidence intervals or evidence that either architecture is universally optimal.

![Whole-game loss](../models/whole_game/outputs/reference/loss.png)

![Stint loss](../models/stints/outputs/reference/loss.png)
