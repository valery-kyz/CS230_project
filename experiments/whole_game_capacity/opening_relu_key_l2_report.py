"""Compare a two-layer ReLU teammate key with and without query/key kernel L2."""

from pathlib import Path

import keras
import numpy as np

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.models.ridge import CORE_INPUTS
from ..whole_game_attention_comparison import read_partition, score
from .midseason_attention import measure
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_asof_report import cell
from .opening_forward_ridge import ROOT
from .opening_qk_l2_report import check_model
from .opening_qk_score_gaps import measure_score_gaps
from .opening_tanh_learning_rate_report import evaluate_runs
from .opening_tanh_report import paired_intervals


HERE = Path(__file__).resolve().parent
LABELS = {"ridge": "Ridge", ("original", "control"): "Original", ("original", "kernel"): "Original + L2",
          ("key_mlp", "control"): "ReLU key", ("key_mlp", "kernel"): "ReLU key + L2"}
RUNS = {(name, method): (f"{folder}/{name}", 0.001, 64) for name in ("original", "key_mlp")
        for method, folder in (("control", "forward"), ("kernel", "forward_qk_l2_0p0001"))}


def evaluate(season):
    # Replays validation, verifies the ridge/offset and training-ID hashes, and checks the opening game IDs.
    outcomes, histories, _ = evaluate_runs(season, RUNS)
    panel = read_partition(ASOF_ROOT / season / "data", "test", ATTENTION_INPUTS)
    ridge = keras.saving.load_model(ROOT / season / "ridge/model.keras", compile=False)
    logits = score(ridge, panel, CORE_INPUTS)["logit"]
    truth = panel["home_win"].astype(bool)
    outcomes["ridge"] = np.column_stack(((logits > 0) == truth, np.logaddexp(0, np.where(truth, -logits, logits))))
    models = {}
    for key, (subdir, _, _) in RUNS.items():
        name, method = key
        model = keras.saving.load_model(ROOT / season / subdir / "model.keras", compile=False)
        check_model(model, name, method)
        backbone = model.get_layer("coplay_backbone")
        block = backbone.teammate
        if getattr(backbone, "variant", "original") != name:
            raise ValueError(f"Unexpected backbone in {subdir}")
        if name == "key_mlp":
            hidden, output = block.key_projection.layers
            if (hidden.units, output.units) != (32, 32) or hidden.activation != keras.activations.relu:
                raise ValueError(f"Expected two 32-wide key layers with hidden ReLU in {subdir}")
        else:
            output = block.key_projection
        for layer in (block.query_projection, output, block.value_projection):
            if not isinstance(layer, keras.layers.Dense) or layer.activation != keras.activations.linear:
                raise ValueError(f"Unexpected projection output in {subdir}")
        for external, embedded in zip(ridge.weights, model.get_layer("ridge").weights, strict=True):
            np.testing.assert_array_equal(external.numpy(), embedded.numpy())
        if method == "kernel":
            history = histories[key]
            for total, prediction in (("objective", "loss"), ("val_objective", "val_loss")):
                if not np.all(np.asarray(history[total]) > np.asarray(history[prediction])):
                    raise ValueError(f"Expected positive regularization across training in {subdir}")
        models[key] = model
    concentration = measure(models, panel, pool_ensemble=False)
    teammate = {key: value["teammate"] for key, value in concentration.items()}
    gaps = {}
    if season == FOLDS[-1]:
        for key, model in models.items():
            gaps[key] = measure_score_gaps(model, panel)
            np.testing.assert_allclose(gaps[key]["mean_peak"], teammate[key]["mean_top_weight"], rtol=0, atol=1e-7)
    return outcomes, histories, teammate, gaps


def report(folds):
    earlier, latest = FOLDS[:-1], FOLDS[-1]
    lines = [
        "# Two-layer ReLU teammate keys and mild L2", "",
        "The ReLU model computes the teammate key with a 32-unit dense layer, ReLU and a second 32-unit "
        "dense layer with a linear output. The teammate queries and values each retain one linear projection. "
        "The L2 variants add 0.0001 times the sum of squared teammate query and key kernel entries to the "
        "training objective. This covers both key kernels in the ReLU model. Each architecture uses four heads.", "",
        "All runs use seed 42, matching chronological splits, the same frozen ridge and forward-only training "
        "offsets. Adam uses a learning rate of 0.001 and a batch size of 64. Dropout is 10% in attention and "
        "25% in the scorer. Each run retains the checkpoint with the lowest predictive validation log loss. "
        "The models use actual player minutes and court overlap from completed games. All four season "
        "openings have appeared in earlier comparisons.", "",
        "## Season-opening games", "",
        "Each season cell gives correct picks, accuracy and win log loss. Earlier means weight the three "
        "earlier seasons equally.", "",
        "| Model | Earlier mean accuracy / loss | " + " | ".join(FOLDS) + " |",
        "| --- | ---: |" + " ---: |" * len(FOLDS),
    ]
    for key, label in LABELS.items():
        rows = [folds[s][0][key] for s in FOLDS]
        accuracy, loss = np.mean([r.mean(axis=0) for r in rows[:-1]], axis=0)
        lines.append(f"| {label} | {accuracy:.2%} / {loss:.4f} | " + " | ".join(map(cell, rows)) + " |")
    confident_errors = {key: int((folds[latest][0][key][:, 1] > np.log(10)).sum()) for key in RUNS}
    lines += ["", f"On the {latest} opening, the number of incorrect picks assigned more than 90% probability "
              f"was {confident_errors['original', 'control']} for the original, {confident_errors['original', 'kernel']} "
              f"for the original with L2, {confident_errors['key_mlp', 'control']} for the ReLU key, and "
              f"{confident_errors['key_mlp', 'kernel']} for the ReLU key with L2."]
    lines += ["", "## Concentration of teammate attention", "",
              "Each cell gives the mean largest weight in an attention row and the percentage of rows with "
              "a weight above 99%. Each row is one active player in one head with at least two eligible choices. "
              "Both teams contribute, and the player's own slot is eligible.", "",
              "| Model | Earlier mean | " + " | ".join(FOLDS) + " |", "| --- | ---: |" + " ---: |" * len(FOLDS)]
    for key in RUNS:
        values = np.array([[folds[s][2][key][k] for k in ("mean_top_weight", "rows_over_99pct")] for s in FOLDS])
        cells = [f"{peak:.2%} / {saturated:.2%}" for peak, saturated in [values[:-1].mean(axis=0), *values]]
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    lines += ["", f"During the {latest} opening, the following metrics describe trained teammate query/key "
              "kernels and the resulting scores. The median score gap measures the difference between the two "
              "largest scores before softmax, including the shared-time prior.", "",
              "| Model | Combined kernel norm | Median score gap |", "| --- | ---: | ---: |"]
    for key, g in folds[latest][3].items():
        lines.append(f"| {LABELS[key]} | {g['qk_kernel_norm']:.2f} | {g['median_gap']:.2f} |")
    lines += ["", "## Validation checkpoints", "",
              "Each cell gives the saved epoch and its validation log loss, excluding the L2 penalty.", "",
              "| Model | " + " | ".join(FOLDS) + " |", "| --- |" + " ---: |" * len(FOLDS)]
    for key in RUNS:
        cells = []
        for season in FOLDS:
            h = folds[season][1][key]
            epoch = h["selected_epoch"]
            loss = np.r_[h["initial_validation_loss"], h["val_loss"]][epoch]
            cells.append(f"{epoch} / {loss:.4f}")
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    lines += ["", f"On the {latest} fold, continued training after checkpoint selection gave the following "
              "predictive losses. Training loss is recorded with dropout active.", "",
              "| Model | Saved / final epoch | Training loss at saved / final epoch | "
              "Validation loss at saved / final epoch |", "| --- | ---: | ---: | ---: |"]
    for key in RUNS:
        h = folds[latest][1][key]
        epoch = h["selected_epoch"]
        train_best = f"{h['loss'][epoch-1]:.4f}" if epoch else "n/a"
        val_best = np.r_[h["initial_validation_loss"], h["val_loss"]][epoch]
        lines.append(f"| {LABELS[key]} | {epoch} / {len(h['loss'])} | {train_best} / {h['loss'][-1]:.4f} "
                     f"| {val_best:.4f} / {h['val_loss'][-1]:.4f} |")
    lines += ["", "## Paired differences for the regularized ReLU key", "",
              "Differences subtract the named comparison model. The 95% intervals resample games within "
              "each opening with the fitted checkpoints held fixed.", "",
              "| Compared with | Openings | Accuracy change, percentage points (95% interval) | "
              "Log-loss change (95% interval) |", "| --- | --- | ---: | ---: |"]
    for control in ("ridge", ("original", "control"), ("original", "kernel"), ("key_mlp", "control")):
        for label, seasons in (("Earlier three", earlier), (latest, (latest,))):
            deltas = [folds[s][0]["key_mlp", "kernel"] - folds[s][0][control] for s in seasons]
            (acc, a, b), (loss, c, d) = paired_intervals(deltas)
            lines.append(f"| {LABELS[control]} | {label} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) "
                         f"| {loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "Use the prepared data and ridge fits from the [chronological evaluation](OPENING_FORWARD_RIDGE.md#reproduction).",
              "", "```sh", "export PYTHONPATH=project_demo:.",
              "export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for season in " + " ".join(FOLDS) + "; do", "  for model in original key_mlp; do",
              "    for penalty in 0 0.0001; do",
              "      .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model "$model" --teammate-qk-l2 "$penalty"',
              "    done", "  done", "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_relu_key_l2_report",
              "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    folds = {season: evaluate(season) for season in FOLDS}
    (HERE / "OPENING_RELU_KEY_L2.md").write_text(report(folds))
