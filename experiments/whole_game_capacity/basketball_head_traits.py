"""Describe the profiles selected by the five original models' attention heads."""

import json
from itertools import permutations
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.data.profiles import clean_profile_rows, load_feature_plan, transform
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, inspect_attention
from ..whole_game_attention_comparison import read_partition
from .opening_asof_data import CURRENT, RAW, ROOT as ASOF_ROOT
from .opening_five_seed_attention import SEASON, SEEDS
from .opening_forward_ridge import ROOT

REPORT = Path(__file__).with_name("OPENING_HEAD_PLAYER_TRAITS.md")
STAGES = ("teammate", "opponent")
FEATURES = {
    "base_p100_PTS": "Points/100",
    "base_p100_AST": "Assists/100",
    "base_p100_REB": "Rebounds/100",
    "base_p100_FG3A": "3PA/100",
    "advanced_USG_PCT": "Usage (pp)",
    "base_pg_MIN": "MPG",
    "POSITION_G": "Guard tag (pp)",
    "POSITION_C": "Center tag (pp)",
    "has_season_profile": "Prior profile (pp)",
}
PERCENTAGES = {"advanced_USG_PCT", "POSITION_G", "POSITION_C", "has_season_profile"}


def known_profiles(data, panels, state):
    """Find recipients with all analyzed traits observed in the immediately prior regular season."""
    roster = pd.read_parquet(data / "rosters.parquet", filters=[("partition", "in", list(panels))])
    seasons = list(roster.profile_season.unique())
    archives = [pd.read_parquet(folder / "profiles/profiles.parquet",
                                filters=[("season", "in", seasons), ("season_type", "==", "Regular Season")])
                for folder in (RAW, CURRENT)]
    raw = pd.concat(archives, ignore_index=True)
    plan = load_feature_plan()
    descriptor = json.loads((data / "manifest.json").read_text())["profile_feature_descriptors"]
    values = clean_profile_rows(raw, plan, descriptor)
    features = [plan["feature_names"].index(f) for f in FEATURES if f != "has_season_profile"]
    input_features = [state["feature_names"].index(f) for f in FEATURES if f != "has_season_profile"]
    raw["complete"] = np.isfinite(values[:, features]).all(axis=1)
    raw["archive_row"] = np.arange(len(raw))
    frozen_traits = transform(values, state)[:, input_features]
    slots = roster.merge(raw[["season", "player_id", "complete", "archive_row"]].rename(columns={"season": "profile_season"}),
                         on=["profile_season", "player_id"], how="left", validate="many_to_one")
    masks = {}
    for part, panel in panels.items():
        for side in ("home", "away"):
            prior = slots.loc[slots.partition.eq(part) & slots.side.eq(side) & slots.source.eq("prior")]
            assert prior.archive_row.notna().all()
            np.testing.assert_array_equal(panel["game_id"][prior.row], prior.game_id)
            np.testing.assert_allclose(panel[side][prior.row, prior.slot][:, input_features],
                                       frozen_traits[prior.archive_row.astype(int)], atol=1e-6)
            observed = prior.loc[prior.complete.eq(True)]
            mask = np.zeros_like(panel[side + "_weights"], dtype=bool)
            mask[observed.row, observed.slot] = True
            masks[part, side] = mask
    return masks


def summarize(model, panel, state, known):
    indices = [state["feature_names"].index(f) for f in FEATURES]
    units = np.array([100 if f in PERCENTAGES else 1 for f in FEATURES])
    scales = np.asarray(state["scales"])[indices]
    selections = {stage: [] for stage in STAGES}
    contrasts = {stage: [] for stage in STAGES}
    observed_contrasts = {stage: [] for stage in STAGES}
    for start in range(0, len(panel["game_id"]), 64):
        inputs = {key: panel[key][start:start + 64] for key in ATTENTION_INPUTS}
        details = inspect_attention(model, inputs)
        for side, other in (("home", "away"), ("away", "home")):
            query_active = inputs[side + "_weights"] > 0
            for stage in STAGES:
                targets = side if stage == "teammate" else other
                if stage == "teammate":
                    seconds = inputs[side + "_coplay"]
                else:
                    cross = inputs["cross_coplay"]
                    seconds = cross if side == "home" else cross.swapaxes(1, 2)
                eligible = query_active[:, :, None] & (inputs[targets + "_weights"] > 0)[:, None, :] & (seconds > 0)
                detail = details[side + "_" + stage]
                np.testing.assert_array_equal(eligible, detail["pair_mask"])
                keep = eligible.sum(axis=-1) >= 2
                mask_seconds = np.where(eligible, seconds, 0).astype(np.float64)
                overlap = mask_seconds / np.maximum(mask_seconds.sum(axis=-1, keepdims=True), 1e-30)
                weights = np.asarray(detail["attention_weights"]).swapaxes(1, 2).astype(np.float64)
                np.testing.assert_allclose(weights[keep].sum(axis=-1), 1., atol=1e-6)
                np.testing.assert_allclose(overlap[keep].sum(axis=-1), 1.)
                np.testing.assert_array_equal(np.where(eligible[:, :, None, :], 0, weights), 0)
                # Each difference sums to zero across recipients. Feature centers therefore cancel.
                delta = weights - overlap[:, :, None, :]
                traits = inputs[targets][:, :, indices] * scales * units
                differences = np.einsum("bqhk,bkf->bqhf", delta, traits, optimize=True)
                contrasts[stage].append(differences[keep])
                recipients = known[targets][start:start + 64]
                complete = keep & np.all(~eligible | recipients[:, None, :], axis=-1)
                observed_contrasts[stage].append(differences[complete])
                selections[stage].append(weights[keep].argmax(axis=-1))

    result = {}
    for stage in STAGES:
        restricted = np.concatenate(observed_contrasts[stage])
        if not len(restricted):
            raise ValueError(f"No complete rows in the {stage} stage")
        result[stage] = (np.concatenate(contrasts[stage]).mean(axis=0), np.concatenate(selections[stage]),
                         restricted.mean(axis=0), len(restricted))
    return result


def match(ref, other):
    hits = (ref[:, :, None] == other[:, None, :]).sum(axis=0)
    heads = np.arange(hits.shape[0])
    return list(max(permutations(heads), key=lambda order: hits[heads, order].sum()))


def compute():
    data = ASOF_ROOT / SEASON / "data"
    panels = {p: read_partition(data, p, ATTENTION_INPUTS) for p in ("validation", "test")}
    state = json.loads((data / "preprocessing.json").read_text())
    known = known_profiles(data, panels, state)
    inputs_protocol = None
    reference = {}
    maps, results = {}, {}
    rows = {}
    for seed in SEEDS:
        run = "forward" if seed == 42 else f"forward_seed_{seed}"
        path = ROOT / SEASON / run / "original"
        meta = json.loads((path / "result.json").read_text())
        assert meta["model"] == "original" and meta["training_seed"] == seed
        protocol = (meta["data_manifest_sha256"], meta["protocol"])
        if inputs_protocol is not None and inputs_protocol != protocol:
            raise ValueError("The models used different inputs or training protocols")
        inputs_protocol = protocol
        model = keras.saving.load_model(path / "model.keras", compile=False)
        panels_by_stage = {p: summarize(model, panel, state, {s: known[p, s] for s in ("home", "away")})
                           for p, panel in panels.items()}
        for stage in STAGES:
            val_picks = panels_by_stage["validation"][stage][1]
            if seed == 42:
                reference[stage] = val_picks
            order = match(reference[stage], val_picks)
            maps[seed, stage] = [h + 1 for h in order]
            for p in panels:
                estimates, picks, restricted, nrestricted = panels_by_stage[p][stage]
                rows[p, stage] = len(picks)
                rows[p + "_known", stage] = nrestricted
                results[seed, p, stage] = estimates[order]
                results[seed, p + "_known", stage] = restricted[order]
    return results, maps, rows


def report(results, maps, rows):
    out = ["# Basketball profiles receiving attention", "",
           "Each entry compares the recipient profile weighted by the full attention row to the profile "
           "weighted by seconds shared with that same query player. A positive entry means attention favors "
           "a higher value than court-time exposure alone. Each eligible query player in each game counts equally. "
           "The 2026–27 opening has 286 games and the earlier validation block has 325.", "",
           f"The opening contributes {rows['test', 'teammate']:,} teammate rows and "
           f"{rows['test', 'opponent']:,} opponent rows per head. Each has at least two eligible recipients. "
           "The teammate block includes the player's own slot. The opponent block reads representations already "
           "updated by teammate attention. Its recipient associations refer to the player occupying each slot.", "",
           "Traits are the model's pregame player inputs, translated back from training-standardized units. "
           "Rate columns are per 100 possessions. MPG is profile minutes per game. Usage and tag columns give "
           "percentage-point shifts. Position tags can overlap. Inputs include training-distribution clipping and "
           "imputation. For missing prior-season profiles, the model uses earlier available profiles and its "
           "date-aware fallback. A prior-profile shift measures the preference for having an immediately previous "
           "season profile. Actual shared court seconds come from the completed game. Estimates are descriptive "
           "and repeated appearances by a player contribute multiple rows.", "",
           "The five models use seeds 42, 142, 242, 342 and 442. Within each stage, heads were matched to seed 42 "
           "by the permutation with the most identical top recipient choices on validation games. Matching was fixed "
           "before measuring the opening. Head numbers below belong to the seed-42 reference.", "",
           "## Profiles by head on the opening", "",
           "The first table reports seed 42. The second reports the median for each matched head across all five seeds.", ""]
    labels = " | ".join(FEATURES.values())
    for title, fn in (("Seed 42", lambda stage: results[42, "test", stage]),
                      ("Median across five aligned runs", lambda stage: np.median(
                          [results[s, "test", stage] for s in SEEDS], axis=0))):
        out += [f"### {title}", "", f"| Stage | Head | {labels} |", "| --- | ---: |" + " ---: |" * len(FEATURES)]
        for stage in STAGES:
            for h, row in enumerate(fn(stage), 1):
                out.append(f"| {stage.title()} | {h} | " + " | ".join(f"{n:+.2f}" for n in row) + " |")
        out.append("")
    out += ["## Consistency across seeds and time", "",
            "Each cell gives the range of the five opening contrasts, followed by the count out of five for which "
            "both validation and opening agreed with the direction of the median opening contrast. Magnitudes "
            "close to zero can change sign readily. These descriptive counts share games and players.", "",
            f"| Stage | Head | {labels} |", "| --- | ---: |" + " ---: |" * len(FEATURES)]
    for stage in STAGES:
        test = np.stack([results[s, "test", stage] for s in SEEDS])
        val = np.stack([results[s, "validation", stage] for s in SEEDS])
        typical = np.sign(np.median(test, axis=0))
        consistent = ((np.sign(test) == typical) & (np.sign(val) == typical)).sum(axis=0)
        for head in range(4):
            cells = [f"{v.min():+.1f}…{v.max():+.1f} ({count}/5)" for v, count in
                     zip(test[:, head, :].T, consistent[head], strict=True)]
            out.append(f"| {stage.title()} | {head + 1} | " + " | ".join(cells) + " |")
    out += ["", "## Sensitivity to missing player profiles", "",
            "These rows have complete basketball traits in the immediately preceding regular-season profiles for "
            "every eligible recipient. Each underlying stat passed the model’s source-data cleaning rules before "
            "imputation. This restriction preserves the model's full recipient list and original weights on each "
            f"retained row. The opening includes {rows['test_known', 'teammate']:,} teammate rows and "
            f"{rows['test_known', 'opponent']:,} opponent rows in this subset. Cells give the median shift across "
            "the five matched runs and the count of runs sharing its sign on the restricted opening.", "",
            "| Stage | Head | " + " | ".join(list(FEATURES.values())[:-1]) + " |",
            "| --- | ---: |" + " ---: |" * (len(FEATURES) - 1)]
    for stage in STAGES:
        restricted = np.stack([results[s, "test_known", stage][:, :-1] for s in SEEDS])
        med = np.median(restricted, axis=0)
        counts = (np.sign(restricted) == np.sign(med)).sum(axis=0)
        for head in range(4):
            cells = [f"{v:+.2f} ({n}/5)" for v, n in zip(med[head], counts[head], strict=True)]
            out.append(f"| {stage.title()} | {head + 1} | " + " | ".join(cells) + " |")
    out += ["", "The feature columns in order are " + ", ".join(f"`{f}`" for f in FEATURES) + ".", "",
            "The validation-based head permutations are listed in seed order. Each group gives that seed's native "
            "head numbers for reference heads 1 to 4.", ""]
    for stage in STAGES:
        out.append(f"- {stage.title()} " + ", ".join(f"{s} ({' '.join(map(str, maps[s, stage]))})" for s in SEEDS) + ".")
    out += ["", "## Reproduction", "", "```sh",
            "PYTHONPATH=project_demo:. .venv/bin/python -m experiments.whole_game_capacity.basketball_head_traits", "```"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    REPORT.write_text(report(*compute()))
