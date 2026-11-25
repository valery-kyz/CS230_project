"""Plot completed sweep runs using only their saved configuration and metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

WEIGHT_GRID = (1.0, 0.8, 0.5)


def _read_json(path):
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value in {path}: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            reject_constant(value)
        return number

    return json.loads(Path(path).read_text(), parse_constant=reject_constant,
                      parse_float=finite_float)


def _number(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return float(value)


def _history(path):
    columns = ("epoch", "mse", "val_mse", "loss", "val_loss")
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not set(columns) <= set(rows[0]):
        raise ValueError(f"Missing learning-curve columns in {path}")
    values = []
    for row in rows:
        try:
            epoch, *metrics = (float(row[key]) for key in columns)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid learning-curve values in {path}") from error
        if (not all(math.isfinite(value) for value in (epoch, *metrics))
                or epoch < 0 or epoch != int(epoch) or min(metrics) < 0):
            raise ValueError(f"Invalid learning-curve values in {path}")
        values.append((epoch + 1, *metrics))
    result = np.asarray(values, dtype=float)
    if np.any(np.diff(result[:, 0]) <= 0):
        raise ValueError(f"Epochs must increase in {path}")
    return result


def _run_directory(root, value):
    path = Path(value)
    if not path.is_absolute():
        path = root / path if path.parts[0] == "runs" else root / "runs" / path
    path = path.resolve()
    if not path.is_relative_to(root / "runs"):
        raise ValueError("Run directories must be inside this sweep's runs directory")
    return path


def _completed_directories(root):
    """Use planned runs and current-attempt metadata, never stale directory scans."""
    plan = _read_json(root / "sweep_plan.json")
    entries = plan["runs"]
    planned = {entry["run_id"]: entry for entry in entries}
    if len(planned) != len(entries):
        raise ValueError("Sweep plan contains duplicate run identifiers")
    status_path = root / "status.json"
    if status_path.exists():
        current = _read_json(status_path)["runs"]
    else:
        current = {}
    result = []
    for run_id in planned:
        state = current.get(run_id)
        if status_path.exists():
            if state is None or state.get("status") != "completed":
                continue
            directory = _run_directory(root, state["output_dir"])
        else:
            directory = root / "runs" / run_id
        if (directory / "metrics.json").is_file():
            result.append((run_id, directory))
    return result


def _completed_rows(root):
    rows, histories = [], {}
    for run_id, directory in _completed_directories(root):
        config = _read_json(directory / "config.json")
        metrics = _read_json(directory / "metrics.json")
        if config.get("objective") != "point_difference":
            raise ValueError(f"{run_id}: expected a point-difference regression run")
        history = _history(directory / "history.csv")
        train = metrics["train"]["model"]
        dev = metrics["dev"]["model"]
        alpha = _number(config["loss_config"]["short_stint_weight"], "short_stint_weight")
        beta = _number(config["loss_config"]["garbage_time_weight"], "garbage_time_weight")
        if alpha not in WEIGHT_GRID or beta not in WEIGHT_GRID:
            raise ValueError("This report expects the 1.0, 0.8, 0.5 weight grid")
        seed = config["seed"]
        best_epoch = metrics["best_epoch"]
        if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
                or isinstance(best_epoch, bool) or not isinstance(best_epoch, int)
                or best_epoch not in history[:, 0]):
            raise ValueError(f"{run_id}: invalid seed or best checkpoint epoch")
        row = dict(
            run_id=run_id, short_stint_weight=alpha, garbage_time_weight=beta,
            dropout=_number(config["model_config"]["dropout"], "dropout"),
            learning_rate=_number(config["learning_rate"], "learning_rate"), seed=seed,
            best_epoch=best_epoch, epochs_completed=len(history),
            train_mse=_number(train["mse"], "train MSE", nonnegative=True),
            dev_mse=_number(dev["mse"], "dev MSE", nonnegative=True),
            dev_rmse=_number(dev["rmse"], "dev RMSE", nonnegative=True),
            dev_mae=_number(dev["mae"], "dev MAE", nonnegative=True),
            weighted_dev_mse=_number(dev["weighted_mse"], "weighted dev MSE", nonnegative=True),
            home_advantage=_number(metrics["home_advantage"], "home advantage"),
            constant_dev_mse=_number(metrics["dev"]["constant_baseline"]["mse"],
                                     "constant-baseline dev MSE", nonnegative=True),
            run_dir=str(directory),
        )
        rows.append(row)
        histories[run_id] = history
    if not rows:
        raise ValueError("No completed planned runs are available to report")
    settings = {(row["seed"], row["dropout"], row["learning_rate"]) for row in rows}
    cells = {(row["short_stint_weight"], row["garbage_time_weight"]) for row in rows}
    if len(settings) != 1 or len(cells) != len(rows):
        raise ValueError("A weight-grid report requires one seed/dropout/rate and one run per weight pair")
    baselines = [row["constant_dev_mse"] for row in rows]
    if not np.allclose(baselines, baselines[0], rtol=1e-7, atol=1e-7):
        raise ValueError("Completed runs disagree on the constant dev baseline")
    rows.sort(key=lambda row: (row["dev_mse"], row["run_id"]))
    return [dict(rank=index, **row) for index, row in enumerate(rows, start=1)], histories


def _plot_grid(rows, destination, caption):
    import matplotlib.pyplot as plt

    values = np.full((3, 3), np.nan)
    for row in rows:
        values[WEIGHT_GRID.index(row["short_stint_weight"]),
               WEIGHT_GRID.index(row["garbage_time_weight"])] = row["dev_mse"]
    fig, ax = plt.subplots(figsize=(6.5, 5.3))
    cmap = plt.get_cmap("viridis_r").with_extremes(bad="#eeeeee")
    displayed = ax.imshow(np.ma.masked_invalid(values), cmap=cmap)
    for i in range(3):
        for j in range(3):
            value = values[i, j]
            label = "Not completed" if np.isnan(value) else f"{value:.4f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=10,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3))
    ax.set(xticks=range(3), yticks=range(3), xticklabels=WEIGHT_GRID, yticklabels=WEIGHT_GRID,
           xlabel="Garbage-time weight", ylabel="Short-stint weight",
           title=f"Unweighted dev MSE — lower is better\n{caption}")
    fig.colorbar(displayed, ax=ax, label="Dev MSE (points²)")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _plot_curves(rows, histories, destination, caption, *, weighted=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    train_column, dev_column = (3, 4) if weighted else (1, 2)
    title = "Weighted-loss learning curves" if weighted else "Unweighted MSE learning curves"
    ylabel = "Weighted MSE (points²)" if weighted else "Unweighted MSE (points²)"
    columns = min(3, len(rows))
    row_count = math.ceil(len(rows) / columns)
    fig, axes = plt.subplots(row_count, columns, figsize=(4.5 * columns, 3.3 * row_count),
                             squeeze=False)
    for ax, row in zip(axes.flat, rows):
        history = histories[row["run_id"]]
        ax.plot(history[:, 0], history[:, train_column], label="Train", color="#276FBF")
        ax.plot(history[:, 0], history[:, dev_column], label="Dev", color="#D95F02")
        ax.axvline(row["best_epoch"], linestyle="--", color="0.55", linewidth=1,
                   label=f"Best dev-MSE epoch {row['best_epoch']}")
        ax.set(title=f"Short {row['short_stint_weight']:g}, garbage {row['garbage_time_weight']:g}",
               xlabel="Epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    fig.suptitle(f"{title} for completed runs\n{caption}")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _plot_ranking(rows, destination, caption):
    import matplotlib.pyplot as plt

    labels = [f"Short {row['short_stint_weight']:g}, garbage {row['garbage_time_weight']:g}" for row in rows]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(rows) + 1.6)))
    ax.barh(range(len(rows)), [row["dev_mse"] for row in rows], color="#276FBF")
    ax.axvline(rows[0]["constant_dev_mse"], color="#D95F02", linestyle="--",
               label="Training-mean constant baseline")
    maximum = max(rows[0]["constant_dev_mse"], max(row["dev_mse"] for row in rows))
    for index, row in enumerate(rows):
        ax.text(row["dev_mse"] + maximum * 0.005, index, f"{row['dev_mse']:.4f}",
                va="center", fontsize=9)
    ax.set_xlim(0, maximum * 1.09)
    ax.set(yticks=range(len(rows)), yticklabels=labels, xlabel="Unweighted dev MSE (points²)",
           title=f"Observed validation ranking — lower is better\n{caption}")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def report(root, output_dir=None):
    """Write a ranked CSV and four static plots; never load models or datasets."""
    root = Path(root).resolve()
    rows, histories = _completed_rows(root)
    output = Path(output_dir).resolve() if output_dir else root / "report"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    row = rows[0]
    caption = f"Single seed {row['seed']}; dropout {row['dropout']:g}; learning rate {row['learning_rate']:g}"
    _plot_grid(rows, output / "dev_mse_grid.png", caption)
    _plot_curves(rows, histories, output / "learning_curves.png", caption)
    _plot_curves(rows, histories, output / "weighted_loss_curves.png", caption,
                 weighted=True)
    _plot_ranking(rows, output / "ranking.png", caption)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    rows = report(args.sweep_dir, args.output_dir)
    print(json.dumps(dict(completed_runs=len(rows), best_run=rows[0]["run_id"],
                          best_dev_mse=rows[0]["dev_mse"]), indent=2))


if __name__ == "__main__":
    main()
