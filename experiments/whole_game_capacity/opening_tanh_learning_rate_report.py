"""Compare Adam learning rates for the chronological two-layer query + tanh model."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import archived_predictions, read_partition, score
from .opening_asof_data import FOLDS, ROOT as ASOF_ROOT
from .opening_asof_report import cell, reference_panel
from .opening_forward_ridge import ROOT
from .opening_tanh_report import paired_intervals


HERE = Path(__file__).resolve().parent
RATES = (0.001, 0.0006, 0.0003)
RUNS = {0.001: "forward/tanh_q", 0.0006: "forward_lr_0p0006/tanh_q",
        0.0003: "forward_lr_0p0003/tanh_q", "original": "forward/original"}
FIGURE = ROOT / FOLDS[-1] / "tanh-learning-rates.png"


def evaluate_runs(season, runs, *, data_root=ASOF_ROOT, fit_root=ROOT):
    """Score matched checkpoints specified as (subdirectory, learning rate, batch size)."""
    data_dir = data_root / season / "data"
    manifest_digest = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    games = pd.read_parquet(data_dir / "games.parquet").sort_values("row")
    train = games.loc[games.partition.eq("train") & games.season.ne("2017-18")]
    train_digest = sha256("\n".join(train.game_id).encode()).hexdigest()
    val = read_partition(data_dir, "validation", ATTENTION_INPUTS)
    opening = read_partition(data_dir, "test", ATTENTION_INPUTS)
    reference = reference_panel(season)
    np.testing.assert_array_equal(val["game_id"], games.loc[games.partition.eq("validation"), "game_id"])
    np.testing.assert_array_equal(opening["game_id"], reference.game_id)
    np.testing.assert_array_equal(opening["margin"], reference.margin)
    np.testing.assert_array_equal(opening["home_win"], reference.margin > 0)
    ridge_dir = fit_root / season / "ridge"
    offset_digest = sha256((ridge_dir / "offsets.parquet").read_bytes()).hexdigest()
    ridge_digest = sha256((ridge_dir / "model.keras").read_bytes()).hexdigest()
    outcomes, histories = {}, {}
    base = None
    for key, (subdir, rate, batch_size) in runs.items():
        directory = fit_root / season / subdir
        settings = json.loads((directory / "result.json").read_text())
        protocol = settings["protocol"]
        if (settings["model"] != directory.name or settings["training_seed"] != 42
                or settings["learning_rate"] != rate or settings["batch_size"] != batch_size or settings["epochs"] != 150
                or settings["data_manifest_sha256"] != manifest_digest or protocol["ridge_offsets"] != "forward"
                or protocol["attention_game_ids_sha256"] != train_digest or protocol["attention_train_games"] != len(train)
                or protocol["forward_model_sha256"] != ridge_digest
                or protocol["forward_offsets_sha256"] != offset_digest):
            raise ValueError(f"Unexpected training data or optimizer settings in {directory}")
        model = keras.saving.load_model(directory / "model.keras", compile=False)
        backbone = model.get_layer("coplay_backbone")
        if (getattr(backbone, "variant", "original") != directory.name
                or backbone.teammate_qk_l2 != protocol.get("teammate_qk_l2", 0.)
                or backbone.teammate_row_l2 != protocol.get("teammate_row_l2", 0.)
                or backbone.scorer_dropout != protocol.get("scorer_dropout", .25)):
            raise ValueError(f"Unexpected attention architecture in {directory}")
        saved = archived_predictions(directory.parent, directory.name, "validation", val)
        fresh = score(model, val, ATTENTION_INPUTS)
        # TensorFlow's float32 attention reductions vary slightly across CPU thread counts.
        np.testing.assert_allclose(fresh["total_logit"], saved.total_logit, rtol=1e-6, atol=3e-5)
        validation_loss = np.logaddexp(0, np.where(val["home_win"], -fresh["total_logit"], fresh["total_logit"])).mean()
        history = json.loads((directory / "history.json").read_text())
        valid = np.r_[history["initial_validation_loss"], history["val_loss"]]
        best = history["selected_epoch"]
        if best != settings["selected_epoch"] or best != np.argmin(valid) or len(history["val_loss"]) < 20:
            raise ValueError(f"Unexpected checkpoint epoch or history length in {directory}")
        np.testing.assert_allclose(validation_loss, valid[best], rtol=0, atol=2e-6)
        output = score(model, opening, ATTENTION_INPUTS)
        if base is None:
            base = output["base_logit"]
        else:
            np.testing.assert_allclose(output["base_logit"], base, rtol=0, atol=1e-9)
        logits, _, winners = outcome(output)
        truth = opening["home_win"].astype(bool)
        losses = np.logaddexp(0, np.where(truth, -logits, logits))
        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite opening loss in {directory}")
        outcomes[key] = np.column_stack((winners == truth, losses))
        histories[key] = history
    initial_loss = next(iter(histories.values()))["initial_validation_loss"]
    for history in histories.values():
        np.testing.assert_allclose(initial_loss, history["initial_validation_loss"], rtol=0, atol=2e-6)
    return outcomes, histories, len(train)


def evaluate(season):
    runs = {key: (subdir, RATES[0] if key == "original" else key, 64) for key, subdir in RUNS.items()}
    outcomes, histories, _ = evaluate_runs(season, runs)
    return outcomes, histories


def validation_step(history):
    """Mean absolute change over the 19 transitions between epochs 1 and 20."""
    return np.abs(np.diff(history["val_loss"][:20])).mean()


def plot(histories):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(7.1, 7.6), layout="constrained", facecolor="white")
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    fig.suptitle("Two-layer query + tanh · 2026–27 opening", fontsize=16, fontweight="bold")
    for rate, color in zip(RATES, ("#15497e", "#ac4a19", "#00796b"), strict=True):
        h = histories[rate]
        v = np.r_[h["initial_validation_loss"], h["val_loss"]]
        epochs = np.arange(len(v))
        best = h["selected_epoch"]
        axes[0].plot(epochs[1:], h["loss"], color=color, lw=2, label=f"{rate:g}  (epoch {best})")
        axes[1].plot(epochs, v, color=color, lw=2)
        axes[1].plot(best, v[best], "o", ms=7, mfc="white", mec=color, mew=2, zorder=5)
    for ax, title in zip(axes, ("Training", "Validation · circles mark selected checkpoints"), strict=True):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
        ax.set_ylabel("Win log loss")
        ax.grid(axis="y", color="#dde3e6")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].legend(title="Learning rate (saved epoch)", frameon=False, fontsize=10, loc="upper right")
    axes[-1].set_xlabel("Epoch")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    fig.savefig(FIGURE, dpi=185)


def report(outcomes, histories):
    mean_best = {rate: np.mean([min(histories[s][rate]["initial_validation_loss"],
                                    min(histories[s][rate]["val_loss"])) for s in FOLDS[:-1]]) for rate in RATES}
    best_rate = min(mean_best, key=mean_best.get)
    latest = FOLDS[-1]
    curves = histories[latest]
    lines = [
        "# Learning rate for the two-layer query + tanh model", "",
        f"The lowest mean best validation loss on the three earlier splits was {mean_best[best_rate]:.4f} "
        f"at a learning rate of {best_rate:g}. On the {latest} split the mean absolute validation step was "
        + ", ".join(f"{validation_step(curves[r]):.4f} at {r:g}" for r in RATES) + ".", "",
        "Each run uses seed 42, batch size 64, the same chronological ridge predictions and the same "
        "training, validation and opening games. Only Adam’s learning rate changes. Checkpoints are selected "
        "by minimum validation log loss, with 20 epochs of early-stopping patience. These season openings "
        "have been examined in earlier experiments. The first comparison used 0.001 and 0.0003. "
        "The intermediate rate of 0.0006 was added after examining the initial results.", "",
        "## Training curves", "",
        "The mean validation step is the average absolute change in validation loss over the 19 transitions "
        "from epoch 1 through epoch 20. The step measure uses the same epochs for all rates. "
        "The final validation loss is from the last epoch each fit ran.", "",
        "| Opening | Learning rate | Mean validation step | Selected / last epoch | Best validation loss | Final validation loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for season in FOLDS:
        for rate in RATES:
            h = histories[season][rate]
            valid = np.r_[h["initial_validation_loss"], h["val_loss"]]
            best = h["selected_epoch"]
            lines.append(f"| {season} | {rate:g} | {validation_step(h):.4f} | {best} / {len(valid)-1} "
                         f"| {valid[best]:.4f} | {valid[-1]:.4f} |")
    lines += ["", "| Learning rate | Mean validation step, earlier three | Mean best validation loss, earlier three |",
              "| ---: | ---: | ---: |"]
    for rate in RATES:
        past = [histories[s][rate] for s in FOLDS[:-1]]
        movement = np.mean([validation_step(h) for h in past])
        lines.append(f"| {rate:g} | {movement:.4f} | {mean_best[rate]:.4f} |")
    lines += ["", f"![Epoch-by-epoch training and validation loss]({FIGURE.relative_to(HERE)})", "",
              "Epoch zero is the shared ridge-only validation score. Each line shows the recorded epoch losses.", "",
              "## Opening games", "", "Each season cell gives correct picks, accuracy and win log loss. "
              "The historical mean weights the three earlier seasons equally.", "",
              "| Model | Historical mean accuracy / loss | " + " | ".join(FOLDS) + " |",
              "| --- | ---: |" + " ---: |" * len(FOLDS)]
    labels = {"original": "Original ridge + co-play", **{r: f"Query + tanh, {r:g}" for r in RATES}}
    for key, label in labels.items():
        by_season = [outcomes[s][key] for s in FOLDS]
        acc, loss = np.mean([m.mean(axis=0) for m in by_season[:-1]], axis=0)
        lines.append(f"| {label} | {acc:.2%} / {loss:.4f} | " + " | ".join(cell(m) for m in by_season) + " |")
    lines += ["", "Paired differences below subtract the 0.001 model from each lower-rate model. "
              "The 95% intervals resample games within each opening with the fitted checkpoints held fixed.", "",
              "| Lower rate | Openings | Accuracy change, percentage points (95% interval) | Log-loss change (95% interval) |",
              "| ---: | --- | ---: | ---: |"]
    for rate in RATES[1:]:
        for label, seasons in (("Earlier three", FOLDS[:-1]), (FOLDS[-1], FOLDS[-1:])):
            changes = [outcomes[s][rate] - outcomes[s][RATES[0]] for s in seasons]
            (acc, a, b), (loss, c, d) = paired_intervals(changes)
            lines.append(f"| {rate:g} | {label} | {100*acc:+.2f} ({100*a:+.2f}, {100*b:+.2f}) "
                         f"| {loss:+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += ["", "## Reproduction", "", "Use the prepared data and standard-rate fits from the "
              "[chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).", "", "```sh",
              "for season in " + " ".join(FOLDS) + "; do",
              "  for rate in 0.0003 0.0006; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model tanh_q --learning-rate "$rate"',
              "  done", "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_tanh_learning_rate_report", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    outcomes, histories = {}, {}
    for season in FOLDS:
        outcomes[season], histories[season] = evaluate(season)
    plot(histories[FOLDS[-1]])
    (HERE / "OPENING_TANH_LEARNING_RATE.md").write_text(report(outcomes, histories))
