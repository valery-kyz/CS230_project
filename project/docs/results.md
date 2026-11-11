# Reference results

| Model | Train / dev / test examples | Dev accuracy | Constant accuracy | Dev BCE |
|---|---|---:|---:|---:|
| Whole-game MLP | 2,743 / 582 / 589 games | 70.27% | 53.95% | 0.590367 |
| Stint MLP | 42,346 / 9,360 / 9,330 stints | 56.01% | 50.67% | 0.684182 |

The constant model always emits the training home-win frequency. 
The two neural models solve different tasks; their accuracies are not directly comparable. Whole-game results use the previously matched comparison cohort. Stints span 2,753 / 586 / 591 games.

Checkpoints were selected at epochs 8 (whole game) and 15 (stints), using dev BCE. Both improve over the constant baseline, while the stint signal remains modest.

### Whole-game loss
![Whole-game loss](../models/whole_game/outputs/reference/loss.png)

### Stint loss
![Stint loss](../models/stints/outputs/reference/loss.png)
