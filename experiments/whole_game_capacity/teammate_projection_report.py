"""Evaluate teammate projection variants on the project's matched ridge + co-play splits."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import REFERENCE, read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_training_seasons.report import clustered_intervals
from . import teammate_projection_model  # Register checkpoint layers for Keras.
from .midseason_attention import measure
from .midseason_data import DATA


HERE = Path(__file__).resolve().parent
RUNS = HERE / "artifacts/teammate_projections"
LABELS = {"baseline": "Original", "key_mlp": "Two-layer key", "key_value_mlp": "Two-layer key and value",
          "qk_tanh": "Tanh query and key"}
PANELS = {"validation": "Validation", "test": "Historical test", "forward": "2026–27 test"}


def read_run(protocol, seed, forward_panel):
    if protocol == "Chronological":
        data_dir, baseline = DATA, DATA.parent / "hybrid_42"
        run_name = f"chronological_{seed}"
    else:
        archive = REFERENCE / f"seed_{seed}"
        data_dir, baseline = archive / "data", archive / "run/ridge_coplay_attention"
        run_name = f"shuffled_{seed}"
    folders = {arm: baseline if arm == "baseline" else RUNS / run_name / arm for arm in LABELS}
    manifest_hash = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    for arm, folder in folders.items():
        if arm != "baseline":
            fit = json.loads((folder / "result.json").read_text())
            if (fit["split"], fit["training_seed"], fit["model"], fit["data_manifest_sha256"]) != (
                    run_name, seed, arm, manifest_hash):
                raise ValueError(f"Unexpected fitted checkpoint at {folder}")
    models = {arm: keras.saving.load_model(folder / "model.keras", compile=False) for arm, folder in folders.items()}
    epochs = {arm: json.loads((folder / "history.json").read_text())["selected_epoch"] for arm, folder in folders.items()}
    parameters = {arm: sum(int(np.prod(w.shape)) for w in model.trainable_weights) for arm, model in models.items()}
    rows, games = [], []
    for panel in PANELS:
        data = (build_panel(data_dir, *forward_panel)[0] if panel == "forward"
                else read_partition(data_dir, panel, ATTENTION_INPUTS))
        ids = pd.Index(data["game_id"], name="game_id")
        labels = np.array(data["home_win"], dtype=bool)
        np.testing.assert_array_equal(labels, data["margin"] > 0)
        if not ids.is_unique:
            raise ValueError(f"Repeated game ID in {run_name}/{panel}")
        scores = {arm: score(model, data, ATTENTION_INPUTS) for arm, model in models.items()}
        sharp = measure(models, data, pool_ensemble=False)
        for arm, outputs in scores.items():
            logits, _, winners = outcome(outputs)
            np.testing.assert_allclose(outputs["base_logit"], scores["baseline"]["base_logit"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(logits, outputs["base_logit"] + outputs["correction_logit"], rtol=0, atol=1e-9)
            if panel == "validation":
                saved = pd.read_parquet(folders[arm] / "predictions-validation.parquet").set_index("game_id")
                np.testing.assert_array_equal(ids, saved.index)
                np.testing.assert_array_equal(labels, saved.home_win)
                # Floating-point reduction order can vary with the TensorFlow thread count.
                np.testing.assert_array_equal(winners, saved.total_logit > 0)
                np.testing.assert_allclose(logits, saved.total_logit, rtol=1e-5, atol=1e-4)
            correct = winners == labels
            loss = np.logaddexp(0, np.where(labels, -logits, logits))
            row = dict(protocol=protocol, seed=seed, panel=panel, arm=arm, epoch=epochs[arm], parameters=parameters[arm], games=len(ids),
                       correct=int(correct.sum()), accuracy=correct.mean(), log_loss=loss.mean())
            for stage in ("teammate", "opponent"):
                stats = sharp[arm][stage]
                row[stage + "_peak"] = stats["mean_top_weight"]
                row[stage + "_above"] = stats["rows_over_99pct"]
                row[stage + "_rows"] = stats["head_rows"]
            rows.append(row)
            games.append(pd.DataFrame(dict(protocol=protocol, panel=panel, seed=seed, game_id=ids, arm=arm,
                                           accuracy=correct.astype(float), log_loss=loss)))
    return rows, pd.concat(games, ignore_index=True)


def markdown(summary, games):
    sizes = summary[["arm", "parameters"]].drop_duplicates().set_index("arm", verify_integrity=True).parameters
    lines = [
        "# Teammate projection experiments in ridge + co-play", "",
        "Each model has four 8-dimensional heads. The two-layer key uses a 32-unit dense layer, ReLU and a "
        "32-unit linear output. The two-layer key and value applies that architecture separately to each "
        "projection. The tanh variant applies tanh after the linear query and key projections. The variants "
        "act in the teammate block. All fits within each split share ridge offsets, the opponent architecture, "
        "game inputs and checkpoint selection by validation win log loss.", "",
        "Trainable parameters total " + ", ".join(f"{sizes[a]:,} for {label.lower()}" for a, label in LABELS.items()) + ".", "",
        "The primary shuffled splits use seeds 42–44. Each trains on 10,267 games and uses 582 validation "
        "and 590 historical test games. The chronological fit uses seed 42 and trains on 10,790 games through "
        "January 22, 2026. Its 325 validation games end March 12. Its 324 historical test games run from "
        "March 13 through June 13. Every fit is also evaluated on the same 286 games from October 20 through "
        "November 28, 2026. Those games have appeared in previous project evaluations. All inputs use actual "
        "minutes and court overlap. The shuffled historical protocol uses a season-end fallback for missing "
        "opening profiles. The chronological fit and later-season tests use previous-season profiles.", "",
        "## Winner prediction", "",
        "Each cell gives accuracy and win log loss. Lower log loss is better. Shuffled scores average individual "
        "model evaluations across the indicated splits. Each split contributes the same number of games.", "",
        "| Training | Evaluation | Games per fit | " + " | ".join(LABELS.values()) + " |",
        "| --- | --- | ---: |" + " ---: |" * len(LABELS),
    ]
    groups = summary.groupby(["protocol", "panel"], sort=False)
    for (protocol, panel), group in groups:
        means = group.groupby("arm")[["accuracy", "log_loss"]].mean()
        cells = [f"{means.loc[a, 'accuracy']:.2%} / {means.loc[a, 'log_loss']:.4f}" for a in LABELS]
        lines.append(f"| {protocol} | {PANELS[panel]} | {group.games.iloc[0]} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Attention concentration", "",
        "Peaks are measured per player and head, pooling both rosters and all evaluated seeds. Only rows with "
        "at least two eligible players enter these statistics. Each cell gives the mean largest weight and the "
        "percentage of rows assigning more than 99% to one eligible player.", "",
        "| Training | Evaluation | Stage | " + " | ".join(LABELS.values()) + " |",
        "| --- | --- | --- |" + " ---: |" * len(LABELS),
    ]
    for (protocol, panel), group in groups:
        for stage in ("teammate", "opponent"):
            cells = []
            for arm in LABELS:
                subset = group[group.arm.eq(arm)]
                peak, above = np.average(subset[[stage + "_peak", stage + "_above"]], axis=0,
                                         weights=subset[stage + "_rows"])
                cells.append(f"{peak:.2%} / {above:.2%}")
            lines.append(f"| {protocol} | {PANELS[panel]} | {stage.title()} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Paired test differences", "",
        "Changes are the first model minus the second. The 95% intervals use 4,000 resamples of whole game IDs, "
        "keeping the models paired and including every appearance of a repeated game across seeds together. "
        "They condition on these trained checkpoints.", "",
        "| Training | Evaluation | First minus second | Accuracy change, pp (95% interval) | Log-loss change (95% interval) |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    pairs = [(arm, other) for i, arm in enumerate(LABELS) for other in list(LABELS)[:i]]
    holdouts = games[~games.panel.eq("validation")]
    for (protocol, panel), group in holdouts.groupby(["protocol", "panel"], sort=False):
        metrics = ["accuracy", "log_loss"]
        frame = group.set_index(["seed", "game_id", "arm"], verify_integrity=True)
        for first, second in pairs:
            delta = frame.xs(first, level="arm")[metrics] - frame.xs(second, level="arm")[metrics]
            if not np.isfinite(delta.to_numpy()).all():
                raise ValueError(f"Unpaired observations in {protocol}/{panel}")
            intervals = clustered_intervals(delta.index.get_level_values("game_id"), delta.to_numpy(), draws=4000)["intervals"]
            a, b = np.array(intervals["accuracy"]) * 100
            c, d = intervals["log_loss"]
            lines.append(f"| {protocol} | {PANELS[panel]} | {LABELS[first]} minus {LABELS[second]} | "
                         f"{100 * delta.accuracy.mean():+.2f} ({a:+.2f}, {b:+.2f}) | "
                         f"{delta.log_loss.mean():+.4f} ({c:+.4f}, {d:+.4f}) |")
    lines += [
        "", "## Individual checkpoints", "",
        "Each evaluation cell gives correct picks and log loss. The final columns give attention "
        "concentration on the 2026–27 test for that checkpoint.", "",
        "| Training | Seed | Model | Epoch | Validation | Historical test | 2026–27 test | Teammate peak / rows >99% | "
        "Opponent peak / rows >99% |", "| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for (protocol, seed, arm), group in summary.groupby(["protocol", "seed", "arm"], sort=False):
        by_panel = group.set_index("panel").loc[list(PANELS)]
        cells = [f"{r.correct}/{r.games} / {r.log_loss:.4f}" for r in by_panel.itertuples()]
        f = by_panel.loc["forward"]
        cells.extend([f"{f[s + '_peak']:.2%} / {f[s + '_above']:.2%}" for s in ("teammate", "opponent")])
        lines.append(f"| {protocol} | {seed} | {LABELS[arm]} | {int(f.epoch)} | " + " | ".join(cells) + " |")
    lines += ["", "## Reproduction", "",
              "Run from the repository root using the training environment described in "
              "[the chronological protocol](MIDSEASON.md).", "",
              "```sh", "for split in shuffled_42 shuffled_43 shuffled_44 chronological_42; do",
              "  for variant in key_mlp key_value_mlp qk_tanh; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.teammate_projection_fit "
              "--split \"$split\" --variant \"$variant\"", "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.teammate_projection_report", "```", "",
              "[Shuffled split protocol](DEMO_COMPARISON.md) · [Evaluation code](teammate_projection_report.py)", ""]
    return "\n".join(lines)


def main():
    fits = [("Shuffled 42–44", seed) for seed in (42, 43, 44)] + [("Chronological", 42)]
    forward = load_panel()
    rows, game_frames = [], []
    for protocol, seed in fits:
        print(f"Scoring {protocol}, seed {seed}", flush=True)
        records, games = read_run(protocol, seed, forward)
        rows.extend(records)
        game_frames.append(games)
    report = markdown(pd.DataFrame(rows), pd.concat(game_frames, ignore_index=True))
    (HERE / "TEAMMATE_PROJECTIONS.md").write_text(report)


if __name__ == "__main__":
    main()
