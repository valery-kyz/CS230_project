"""Fit matched hybrids with season-end fallback and compare their 2026–27 predictions."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import HAS_PROFILE, clean_profile_rows, load_feature_plan, transform
from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention
from ..whole_game_attention_comparison import read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from .midseason_fallback_data import DATA, STRICT
from .midseason_fit import fit_hybrid, fit_prepared
from .tanh_query_season_report import LABELS, score_panel as score_strict_panel
from .teammate_projection_model import build_projection_hybrid


def train(model):
    builder = (build_ridge_coplay_attention if model == "original"
               else partial(build_projection_hybrid, "tanh_q"))
    fit_prepared(DATA, DATA.parent / model, 42, partial(fit_hybrid, build_model=builder))


def late_season_profile_check(models, protocol):
    full = read_partition(DATA, "test", ATTENTION_INPUTS)
    strict = read_partition(STRICT, "test", ATTENTION_INPUTS)
    for key in full.keys() - {"home", "away"}:
        np.testing.assert_array_equal(full[key], strict[key])
    plan = load_feature_plan()
    column = plan["feature_names"].index(HAS_PROFILE)
    descriptors = json.loads((DATA / "manifest.json").read_text())["profile_feature_descriptors"]
    state = json.loads((DATA / "preprocessing.json").read_text())
    missing = transform(clean_profile_rows([None], plan, descriptors), state)[0]
    masked = full.copy()
    appearances = 0
    for side in ("home", "away"):
        use_fallback = ((full[side + "_weights"] > 0) & (full[side][:, :, column] == 1)
                        & (strict[side][:, :, column] == 0))
        masked[side] = full[side].copy()
        masked[side][use_fallback] = missing
        appearances += int(use_fallback.sum())
    expected = protocol["historical_profile_sources"]["test"]["season_end"]["appearances"]
    if appearances != expected:
        raise ValueError("Masked appearance count differs from the historical profile audit")

    labels = full["home_win"]
    lines = ["", "## Withholding season-end profiles on the late 2025–26 test", "",
             f"On the same {len(labels)} held-out games, we replaced the {appearances:,} season-end player "
             "appearances with the missing-profile vector used for new players in 2026–27. Each fit keeps "
             "the same weights, player minutes, and court overlaps. Cells give correct picks and log loss.", "",
             "| Model | Season-end profiles available | Season-end profiles withheld |",
             "| --- | ---: | ---: |"]
    cells = {name: [] for name in LABELS}
    for panel in (full, masked):
        outputs = {name: score(model, panel, ATTENTION_INPUTS) for name, model in models.items()}
        np.testing.assert_allclose(outputs["original"]["base_logit"], outputs["tanh_q"]["base_logit"],
                                   rtol=0, atol=1e-9)
        outputs["ridge"] = {"logit": outputs["original"]["base_logit"]}
        for name, result in outputs.items():
            logits, _, picks = outcome(result)
            loss = np.logaddexp(0., np.where(labels, -logits, logits)).mean()
            cells[name].append(f"{(picks == labels).sum()}/{len(labels)} ({np.mean(picks == labels):.2%}) / {loss:.4f}")
    for name, label in LABELS.items():
        lines.append(f"| {label} | " + " | ".join(cells[name]) + " |")
    return lines


def compare():
    strict, _, _, _ = score_strict_panel()
    games, profiles = load_panel()
    data, coverage = build_panel(DATA, games, profiles)
    ids = pd.Index(data["game_id"], name="game_id")
    pd.testing.assert_index_equal(ids, strict.index)
    np.testing.assert_array_equal(data["home_win"], strict.home_win)
    np.testing.assert_array_equal([row[0]["game_date"] for row in games], strict.game_date)
    models, results = {}, {}
    validation = {}
    epochs = {}
    manifest = sha256((DATA / "manifest.json").read_bytes()).hexdigest()
    for name in ("original", "tanh_q"):
        folder = DATA.parent / name
        config = json.loads((folder / "result.json").read_text())
        if (config["model"], config["data_manifest_sha256"], config["training_seed"]) != (name, manifest, 42):
            raise ValueError(f"Unexpected training settings at {folder}")
        epochs[name] = config["selected_epoch"]
        validation[name] = pd.read_parquet(folder / "predictions-validation.parquet").set_index(
            "game_id", verify_integrity=True)
        model = keras.saving.load_model(folder / "model.keras", compile=False)
        models[name] = model
        results[name] = score(model, data, ATTENTION_INPUTS)
        outputs = results[name]
        np.testing.assert_allclose(outputs["total_logit"], outputs["base_logit"] + outputs["correction_logit"],
                                   rtol=0, atol=1e-9)
    pd.testing.assert_index_equal(validation["tanh_q"].index, validation["original"].index)
    np.testing.assert_array_equal(validation["tanh_q"].home_win, validation["original"].home_win)
    np.testing.assert_allclose(validation["tanh_q"].base_logit, validation["original"].base_logit,
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(results["tanh_q"]["base_logit"], results["original"]["base_logit"],
                               rtol=0, atol=1e-9)
    results["ridge"] = {"logit": results["original"]["base_logit"]}
    truth = data["home_win"]
    protocol = json.loads((DATA.parent / "protocol.json").read_text())
    active_players = {player for _, home, away, _ in games for team in (home, away) for player in team.player_id}
    missing_players = active_players.difference(profiles.index)
    lines = ["# Season-end fallback on the matched chronological split", "",
             "The historical training and validation games use the preceding regular-season profile first. "
             "If it is missing, the model uses the final profile from the game's own season and phase "
             "where available. That fallback can include games played after the game being scored, "
             "including dates beyond the split boundary.", "",
             f"The two hybrids trained on the same split as the strict opening-profile comparison, using "
             f"seed 42 and an identical ridge baseline within each protocol. Validation selected epoch "
             f"{epochs['original']} for the original hybrid and {epochs['tanh_q']} for the two-layer query model. "
             "[Historical split and profile coverage](artifacts/chronological_midseason_fallback_2026_27/protocol.json)", "",
             "| Historical split | Prior-season appearances | Season-end appearances | Still missing | Share of minutes supplied by fallback |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, groups in protocol["historical_profile_sources"].items():
        fallback = groups["season_end"]
        lines.append(f"| {name.title()} | {groups['prior']['appearances']:,} | {fallback['appearances']:,} | "
                     f"{groups['unavailable']['appearances']:,} | {fallback['share_of_player_minutes']:.2%} |")
    lines += ["", "## Historical validation with season-end fallback", "",
              "The 325 games from January 23 through March 12, 2026 selected the hybrids' checkpoints. "
              "Their accuracy and log loss use retrospective season-end information for the fallback players.",
              "", "| Model | Selected epoch | Correct picks | Accuracy | Win log loss |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, label in LABELS.items():
        predictions = validation["original" if name == "ridge" else name]
        logits = predictions["base_logit" if name == "ridge" else "total_logit"].to_numpy()
        labels = predictions.home_win.to_numpy(dtype=bool)
        wins = (logits > 0) == labels
        loss = np.logaddexp(0., np.where(labels, -logits, logits)).mean()
        lines.append(f"| {label} | {epochs.get(name, '—')} | {wins.sum()}/{len(wins)} | {wins.mean():.2%} | {loss:.4f} |")
    lines += late_season_profile_check(models, protocol)
    lines += ["", "## 2026–27 season opening", "",
             f"The forward panel contains {len(ids)} completed games from {strict.game_date.iloc[0]} to "
             f"{strict.game_date.iloc[-1]}. Each checkpoint uses its own training preprocessor on the same "
             f"2025–26 regular-season profiles. Those profiles covered {coverage:.2%} of official player minutes. "
             f"The 2026–27 season is in progress, so the {len(missing_players)} of {len(active_players)} active players "
             "without a prior-season profile use the missing-profile vector and retain their game minutes and overlap.", "",
             "Each cell gives correct winner picks, accuracy and win log loss on the 2026–27 panel.", "",
             "| Model | Historical strict opening profiles | Historical season-end fallback |",
             "| --- | ---: | ---: |"]
    for name, label in LABELS.items():
        logits, _, picks = outcome(results[name])
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite predictions for {name}")
        wins = picks == truth
        loss = np.logaddexp(0., np.where(truth, -logits, logits)).mean()
        old = strict[name + "_correct"]
        lines.append(f"| {label} | {old.sum()}/{len(old)} ({old.mean():.2%}) / {strict[name+'_loss'].mean():.4f} "
                     f"| {wins.sum()}/{len(wins)} ({wins.mean():.2%}) / {loss:.4f} |")
    lines += ["", "## When the hybrids changed ridge’s pick in 2026–27", "",
              "Positive log-loss gains mean the hybrid assigned better probabilities than ridge on average "
              "within that group. All three models here used season-end fallback in historical training.", "",
              "| Hybrid | Same pick | Changed pick | Ridge errors corrected | New errors | "
              "Log-loss gain on same picks | Log-loss gain on changed picks |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    ridge_logit, _, ridge_pick = outcome(results["ridge"])
    ridge_loss = np.logaddexp(0., np.where(truth, -ridge_logit, ridge_logit))
    for name in models:
        logits, _, picks = outcome(results[name])
        agreed = picks == ridge_pick
        gain = ridge_loss - np.logaddexp(0., np.where(truth, -logits, logits))
        lines.append(f"| {LABELS[name]} | {agreed.sum()} | {(~agreed).sum()} | "
                     f"{((~agreed) & (picks == truth)).sum()} | {((~agreed) & (picks != truth)).sum()} | "
                     f"{gain[agreed].mean():+.4f} | {gain[~agreed].mean():+.4f} |")
    lines += ["", "## Reproduction", "",
              "Use the [midseason experiment environment](MIDSEASON.md#reproduce) and run from the repository root.",
              "", "```sh", ".venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_data",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --fit original",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --fit tanh_q",
              ".venv/bin/python -m experiments.whole_game_capacity.midseason_fallback_fit --report", "```", ""]
    Path(__file__).with_name("MIDSEASON_FALLBACK.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--fit", choices=("original", "tanh_q"))
    task.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.fit:
        train(args.fit)
    else:
        compare()
