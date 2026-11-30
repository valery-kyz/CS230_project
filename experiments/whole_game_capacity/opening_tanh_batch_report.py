"""Compare batch sizes with the same chronological query + tanh training protocol."""

from math import ceil

import numpy as np

from .opening_asof_data import FOLDS
from .opening_asof_report import cell
from .opening_forward_ridge import ROOT
from .opening_tanh_learning_rate_report import HERE, evaluate_runs
from .opening_tanh_report import paired_intervals


BATCHES = (32, 64, 128)
RUNS = {batch: ("forward/tanh_q" if batch == 64 else f"forward_batch_{batch}/tanh_q", 0.001, batch)
        for batch in BATCHES}
FIGURE = ROOT / FOLDS[-1] / "tanh-batch-sizes.png"


def epoch_stats(history, batch, train_count):
    validation = np.r_[history["initial_validation_loss"], history["val_loss"]]
    best = history["selected_epoch"]
    if best + 10 >= len(validation):
        raise ValueError("Ten validation epochs after the best checkpoint are required for this diagnostic")
    steps_per_epoch = ceil(train_count / batch)
    extra_epochs = round(4 * ceil(train_count / 64) / steps_per_epoch)
    return {
        "best": best, "update": steps_per_epoch * best, "last": len(validation) - 1,
        "minimum": validation[best], "final": validation[-1], "drift": validation[best + 10] - validation[best],
        "extra_steps": steps_per_epoch * extra_epochs, "step_drift": validation[best + extra_epochs] - validation[best],
    }


def plot(histories):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(7.1, 7.6), layout="constrained", facecolor="white")
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    fig.suptitle("Two-layer query + tanh · 2026–27 opening", fontsize=16, fontweight="bold")
    for batch, color in zip(BATCHES, ("#ac4a19", "#15497e", "#00796b"), strict=True):
        h = histories[batch]
        val = np.r_[h["initial_validation_loss"], h["val_loss"]]
        epochs, best = np.arange(len(val)), h["selected_epoch"]
        axes[0].plot(epochs[1:], h["loss"], color=color, lw=2, label=f"{batch}  (epoch {best})")
        axes[1].plot(epochs, val, color=color, lw=2)
        axes[1].plot(best, val[best], "o", ms=7, mfc="white", mec=color, mew=2, zorder=5)
    axes[0].legend(title="Batch size (saved epoch)", frameon=False, fontsize=10)
    for ax, title in zip(axes, ("Training", "Validation · circles mark saved checkpoints"), strict=True):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
        ax.set_ylabel("Win log loss")
        ax.grid(axis="y", color="#dde3e6")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[-1].set_xlabel("Epoch")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    fig.savefig(FIGURE, dpi=185)


def report(outcomes, histories, train_counts):
    stats = {s: {b: epoch_stats(histories[s][b], b, train_counts[s]) for b in BATCHES} for s in FOLDS}
    past, latest = FOLDS[:-1], FOLDS[-1]
    mean_validation = {b: np.mean([stats[s][b]["minimum"] for s in past]) for b in BATCHES}
    chosen = min(mean_validation, key=mean_validation.get)
    lines = [
        "# Batch size for the two-layer query + tanh model", "",
        f"Batch size **{chosen}** had the lowest average best validation loss on the three earlier splits "
        f"({mean_validation[chosen]:.4f}). The comparison uses a single training seed (42).",
        "", "All runs use Adam at 0.001, the same four chronological splits, frozen ridge, architecture, "
        "dropout and checkpoint selection. Batch 64 is the previous run. Changing batch size also changes "
        "the number of Adam updates per pass over the data. Early stopping uses 20 epochs of patience. "
        "The opening games have appeared in prior experiments.", "",
        "Each training process sets four TensorFlow intra-op threads and one inter-op thread. The attention "
        "blocks use 10% dropout on attention weights, attention updates and feed-forward activations. "
        "The scorer uses 25% dropout after each hidden layer. The neural optimizer is Adam with weight "
        "decay disabled and no L2 kernel penalty. The frozen ridge fit uses an L2 coefficient penalty of "
        "0.1 and a freely fitted intercept.", "",
        "## Validation and opening performance", "",
        "Each of the three earlier seasons has equal weight. Model selection uses their validation scores. "
        "Each opening cell gives the number of correct winners, accuracy and log loss.", "",
        "| Batch | Earlier mean best validation loss | Earlier opening accuracy / loss | " + " | ".join(FOLDS) + " |",
        "| ---: | ---: | ---: |" + " ---: |" * len(FOLDS),
    ]
    for batch in BATCHES:
        acc, loss = np.mean([outcomes[s][batch].mean(axis=0) for s in past], axis=0)
        cells = [cell(outcomes[s][batch]) for s in FOLDS]
        lines.append(f"| {batch} | {mean_validation[batch]:.4f} | {acc:.2%} / {loss:.4f} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Checkpoint and subsequent training", "",
        "The selected epoch minimizes validation loss. The ten-epoch change measures validation loss "
        "ten epochs later minus its value at selection. A positive change means validation performance "
        "worsened. The update count includes the last, possibly partial, batch in each epoch.", "",
        "| Opening | Batch | Saved / last epoch | Adam updates at saved epoch | Best validation loss | Change after 10 epochs | Last validation loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for season in FOLDS:
        for b in BATCHES:
            h = stats[season][b]
            lines.append(f"| {season} | {b} | {h['best']} / {h['last']} | {h['update']:,} | {h['minimum']:.4f} "
                         f"| {h['drift']:+.4f} | {h['final']:.4f} |")
    lines += [
        "", f"![Training and validation by batch size on the latest split]({FIGURE.relative_to(HERE)})", "",
        f"On the latest split, each epoch covers {train_counts[latest]:,} attention-training games and takes "
        + ", ".join(f"{ceil(train_counts[latest] / b)} updates at batch {b}" for b in BATCHES) + ".",
        "", "The following diagnostic compares validation loss after approximately the same number of "
        "additional Adam updates beyond each saved checkpoint. Each run is measured at the epoch boundary "
        "nearest to four extra epochs at batch 64 for its split.", "",
        "| Batch | Earlier mean change after comparable updates | Additional updates on latest split | Latest validation loss change |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for b in BATCHES:
        historical_change = np.mean([stats[s][b]["step_drift"] for s in past])
        latest_stats = stats[latest][b]
        lines.append(f"| {b} | {historical_change:+.4f} | {latest_stats['extra_steps']} | {latest_stats['step_drift']:+.4f} |")
    lines += [
        "", "## Paired comparisons", "",
        "Differences subtract batch 64 from each alternative. The intervals use paired game resampling "
        "within each opening with the checkpoints held fixed.", "",
        "| Batch | Openings | Accuracy change, percentage points (95% interval) | Log loss change (95% interval) |",
        "| ---: | --- | ---: | ---: |",
    ]
    for batch in (32, 128):
        for label, seasons in (("Earlier three", past), (latest, [latest])):
            diff = [outcomes[s][batch] - outcomes[s][64] for s in seasons]
            (acc, low_acc, high_acc), (loss, low_loss, high_loss) = paired_intervals(diff)
            lines.append(f"| {batch} | {label} | {100*acc:+.2f} ({100*low_acc:+.2f}, {100*high_acc:+.2f}) "
                         f"| {loss:+.4f} ({low_loss:+.4f}, {high_loss:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "Use the prepared data, environment and batch-64 fits from the "
              "[chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).", "", "```sh",
              "export PYTHONPATH=project_demo",
              "export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for season in " + " ".join(FOLDS) + "; do", "  for batch in 32 128; do",
              '    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit --season "$season" '
              '--policy forward --model tanh_q --batch-size "$batch"', "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_tanh_batch_report", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    outcomes, histories, counts = {}, {}, {}
    for season in FOLDS:
        outcomes[season], histories[season], counts[season] = evaluate_runs(season, RUNS)
    plot(histories[FOLDS[-1]])
    (HERE / "OPENING_TANH_BATCH.md").write_text(report(outcomes, histories, counts))
