"""Compare the three date-matched predictors and their native attention distributions."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from nba_lineup_demo.train import _write_json
from ..whole_game_attention_comparison import REFERENCE, read_partition
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from ..whole_game_teammate_pre_norm.showcase_blend import SNAPSHOT
from ..whole_game_training_seasons.report import clustered_intervals
from . import chronological_data
from .chronological_report import evaluate
from .midseason_attention import measure
from .midseason_data import DATA, read_development
from .standalone_export import export_ensemble


HERE = Path(__file__).resolve().parent
LABELS = {"hybrid": "Ridge + co-play attention", "standalone": "Standalone co-play attention",
          "ensemble": "Two standalone models, averaged"}
DIRS = {"hybrid": "hybrid_42", "standalone": "standalone_42", "replica": "standalone_142"}
SPLITS = {"validation": "Checkpoint validation", "test": "Late 2025–26 test", "forward": "2026–27 test"}


def changes(frame, first, other):
    labels = frame.home_win.to_numpy(bool)
    a = frame[first].to_numpy()
    b = frame[other].to_numpy()
    correct = ((a > .5) == labels).astype(float) - ((b > .5) == labels)
    # Use the log likelihood of the actual winner for each paired probability.
    pa, pb = (np.where(labels, p, 1 - p) for p in (a, b))
    if np.any(pa <= 0) or np.any(pb <= 0):
        raise ValueError("Expected positive observed-winner probabilities in this panel")
    diffs = np.column_stack((correct, np.log(pb) - np.log(pa)))
    return {"accuracy": float(correct.mean()), "log_loss": float(diffs[:, 1].mean()),
            "wrong_to_correct": int((correct > 0).sum()), "correct_to_wrong": int((correct < 0).sum()),
            "paired_intervals": clustered_intervals(frame.index, diffs, draws=4000)["intervals"]}


def previous_scores(frame):
    prior = pd.read_parquet(chronological_data.DATA.parent / "predictions-test.parquet").set_index(
        "game_id", verify_integrity=True).loc[frame.index]
    np.testing.assert_array_equal(prior.home_win, frame.home_win)
    np.testing.assert_array_equal(prior.game_date, frame.game_date)
    delta = {}
    for name, column in (("standalone", "seed_42_home_win_probability"), ("ensemble", "ensemble_home_win_probability")):
        pair = frame[["home_win", column]].assign(previous=prior[column])
        delta[name] = changes(pair, column, "previous")
    return delta


def original_reference(games, profiles, dates):
    # The original shuffled splits overlap spring 2026. Compare only on the later season.
    archive = REFERENCE / "seed_42"
    saved = HERE / "artifacts/standalone"
    paths = {"seed_42": SNAPSHOT / "models/coplay_attention/model.keras",
             "hybrid": SNAPSHOT / "models/ridge_coplay_attention/model.keras",
             "seed_142": saved / "variant_0/seed_42/model.keras",
             "ensemble": saved / "two_standard/seed_42/model.keras"}
    predictors = {key: keras.saving.load_model(path, compile=False) for key, path in paths.items()}
    data, _ = build_panel(archive / "data", games, profiles)
    _, stats = evaluate(predictors, data, dates)
    stats["models"]["standalone"] = stats["models"].pop("seed_42")
    stats["models"]["replica"] = stats["models"].pop("seed_142")
    stats["sharpness"] = measure({"standalone": predictors["seed_42"], "replica": predictors["seed_142"],
                                  "hybrid": predictors["hybrid"]}, data)
    return stats


def prior_chronological_attention(games, profiles):
    data, _ = build_panel(chronological_data.DATA, games, profiles)
    models = {name: keras.saving.load_model(chronological_data.DATA.parent / f"seed_{seed}/model.keras", compile=False)
              for name, seed in (("standalone", 42), ("replica", 142))}
    return measure(models, data)


def markdown(report):
    protocol, panels = report["protocol"], report["panels"]
    train = protocol["development"]["train"]
    lines = ["# Chronological comparison with half of 2025–26 in training", "",
             f"All three predictors use {train['count']:,} training games through {train['last_date']}. "
             f"The first {protocol['season_games_in_train']} of {protocol['season_games']:,} eligible games in "
             "2025–26 enter training. Two whole-date cutoffs at 50% and 75% separate training, validation and "
             "the late-season test. The cutoffs use game counts. Each model selects its epoch by validation win log loss. "
             "The second test follows in 2026–27. Player profiles come from the previous regular season and preprocessing "
             "uses the training games. The inputs include actual game minutes and rotations.", "",
             "The ridge hybrid and regular standalone model use their original architectures with seed 42. "
             "The ensemble averages the home-win probabilities from that standalone model and another with seed 142. "
             "All use the original shared-time prior, with a fixed attention blend of 0%.", "",
             "| Set | Dates | Games | Ridge + co-play | Standalone | Standalone ensemble |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split, label in SPLITS.items():
        row = panels[split]
        cells = [f"{row['models'][name]['correct']} ({row['models'][name]['accuracy']:.2%}) / "
                 f"{row['models'][name]['log_loss']:.4f}" for name in LABELS]
        lines.append(f"| {label} | {row['first_date']} to {row['last_date']} | {row['games']} | "
                     + " | ".join(cells) + " |")
    lines += ["", "Cells give correct picks (accuracy) / win log loss. Lower log loss is better. "
              "Both test panels were excluded from training and checkpoint selection. The 2026–27 panel also "
              "appeared in earlier project experiments.", "", "## Attention sharpness", "",
              "For each player and head, take the largest weight among eligible players. Rows with fewer "
              "than two eligible players are excluded. Both teams are included. Each table cell gives the "
              "mean largest weight and, after the slash, the percentage of head rows whose largest weight "
              "exceeds 99%. The ensemble pools the native heads from both members, four per stage per member. "
              "Each member uses its own matrices to compute its prediction.", "",
              "| Set | Model | Teammate mean max / rows >99% | Opponent mean max / rows >99% |",
              "| --- | --- | ---: | ---: |"]
    for split in ("test", "forward"):
        for name, label in LABELS.items():
            sharp = panels[split]["sharpness"][name]
            cells = [f"{sharp[s]['mean_top_weight']:.2%} / {sharp[s]['rows_over_99pct']:.2%}"
                     for s in ("teammate", "opponent")]
            lines.append(f"| {SPLITS[split]} | {label} | " + " | ".join(cells) + " |")
    lines += ["", "The latest 2026–27 game in this panel in which Anthony Edwards played is an example "
              "of one player's query row in every head of the refitted models. "
              "[Teammate heads](artifacts/chronological_midseason_2026_27/edwards_teammate_attention.png) · "
              "[Opponent heads](artifacts/chronological_midseason_2026_27/edwards_opponent_attention.png)", "",
              "## Differences on the same games", "",
              "| Test panel | First model minus comparison | Accuracy change, pp (95% interval) | "
              "Log-loss change (95% interval) |", "| --- | --- | ---: | ---: |"]
    for split in ("test", "forward"):
        diffs = panels[split]["pairwise"].copy()
        if split == "forward":
            diffs.update({f"New {key} minus earlier chronological {key}": d
                          for key, d in report["versus_prior_chronological"].items()})
        for label, d in diffs.items():
            (al, ah), (ll, lh) = [d["paired_intervals"][k] for k in ("accuracy", "log_loss")]
            lines.append(f"| {SPLITS[split]} | {label} | {100*d['accuracy']:+.2f} ({100*al:+.2f}, {100*ah:+.2f}) "
                         f"| {d['log_loss']:+.4f} ({ll:+.4f}, {lh:+.4f}) |")
    lines += ["", "Intervals use 4,000 paired bootstrap draws of games for these fixed checkpoints. "
              "The earlier chronological ensemble trained through 2024–25 and used the full 2025–26 season "
              "for checkpoint selection. The new runs extend training and shorten validation.", "",
              "| 2026–27 attention | Earlier teammate mean max | Updated teammate mean max | "
              "Earlier opponent mean max | Updated opponent mean max |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key in ("standalone", "ensemble"):
        old = report["prior_chronological_sharpness"][key]
        new = panels["forward"]["sharpness"][key]
        cells = [f"{s[stage]['mean_top_weight']:.2%}" for stage in ("teammate", "opponent") for s in (old, new)]
        lines.append(f"| {LABELS[key]} | " + " | ".join(cells) + " |")
    ref = report["original_shuffled_reference_2026_27"]
    lines += ["",
              "## Original checkpoint reference", "",
              "These predictors use the earlier seed-42 shuffled training split and its own preprocessor. "
              "The single-model rows use the exact checkpoints distributed with the app. This comparison uses "
              "only the 286 games from 2026–27, which follow the original training data.", "",
              "| Model | Correct | Accuracy | Log loss | Mean largest teammate weight | Mean largest opponent weight |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in LABELS.items():
        m, s = ref["models"][key], ref["sharpness"][key]
        lines.append(f"| {label} | {m['correct']} | {m['accuracy']:.2%} | {m['log_loss']:.4f} | "
                     f"{s['teammate']['mean_top_weight']:.2%} | {s['opponent']['mean_top_weight']:.2%} |")
    lines += ["", "[Per-head results, entropy, counts and individual seeds](midseason.json)", "",
              "## Reproduce", "",
              "```sh",
              "export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_data",
              "for model in hybrid_42 standalone_42 standalone_142; do",
              '  .venv/bin/python -m experiments.whole_game_capacity.midseason_fit --model "$model"',
              "done",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_report",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_heatmap",
              "```", ""]
    return "\n".join(lines)


def main():
    out = DATA.parent
    protocol = json.loads((out / "protocol.json").read_text())
    digest = sha256((DATA / "manifest.json").read_bytes()).hexdigest()
    models, metadata = {}, {}
    for key, dirname in DIRS.items():
        directory = out / dirname
        metadata[key] = json.loads((directory / "result.json").read_text())
        if metadata[key]["data_manifest_sha256"] != digest:
            raise ValueError(f"Unexpected training data for {key}")
        models[key] = keras.saving.load_model(directory / "model.keras", compile=False)
    validation = read_development(DATA)
    export_ensemble([out / DIRS[key] / "model.keras" for key in ("standalone", "replica")],
                    out / "ensemble", (validation,))
    predictors = {"seed_42": models["standalone"], "seed_142": models["replica"], "hybrid": models["hybrid"],
                  "ensemble": keras.saving.load_model(out / "ensemble/model.keras", compile=False)}
    test = read_partition(DATA, "test", ATTENTION_INPUTS)
    games, profiles = load_panel()
    forward, coverage = build_panel(DATA, games, profiles)
    archive = pd.read_parquet(DATA / "games.parquet").set_index("game_id", verify_integrity=True)
    future_dates = pd.Series({game["game_id"]: game["game_date"] for game, *_ in games})
    report = {"protocol": protocol, "fits": metadata, "forward_profile_minute_coverage": coverage, "panels": {}}
    for split, data in (("validation", validation), ("test", test), ("forward", forward)):
        dates = future_dates if split == "forward" else archive.loc[archive.partition.eq(split), "game_date"]
        frame, stats = evaluate(predictors, data, dates)
        stats["models"]["standalone"] = stats["models"].pop("seed_42")
        stats["models"]["replica"] = stats["models"].pop("seed_142")
        frame = frame.rename(columns={"seed_42_home_win_probability": "standalone_home_win_probability",
                                      "seed_142_home_win_probability": "replica_home_win_probability"})
        if split != "validation":
            stats["sharpness"] = measure(models, data)
            stats["pairwise"] = {
                f"{LABELS[a]} minus {LABELS[b]}": changes(frame, a + "_home_win_probability", b + "_home_win_probability")
                for a, b in (("hybrid", "standalone"), ("ensemble", "standalone"), ("ensemble", "hybrid"))}
        else:
            for key, fit in metadata.items():
                np.testing.assert_allclose(stats["models"][key]["log_loss"], fit["validation"]["win_log_loss"], atol=1e-7)
        if split == "forward":
            report["versus_prior_chronological"] = previous_scores(frame.rename(
                columns={"standalone_home_win_probability": "seed_42_home_win_probability"}))
        report["panels"][split] = stats
        frame.reset_index().to_parquet(out / f"predictions-{split}.parquet", index=False)
    report["original_shuffled_reference_2026_27"] = original_reference(games, profiles, future_dates)
    report["prior_chronological_sharpness"] = prior_chronological_attention(games, profiles)
    _write_json(HERE / "midseason.json", report)
    (HERE / "MIDSEASON.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
