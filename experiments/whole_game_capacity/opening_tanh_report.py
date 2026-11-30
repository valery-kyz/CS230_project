"""Compare tanh and two-layer teammate projections on the three existing season openings."""

from hashlib import sha256
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.attention import HEAD_WIDTH
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS
from ..whole_game_attention_comparison import read_partition, score
from .midseason_attention import measure
from .opening_fold_data import FOLDS, ROOT
from .teammate_projection_model import TANH_MLP_VARIANTS


CONTROLS = ("original", "qk_tanh", "key_mlp", "key_value_mlp")
LABELS = {
    "original": "Original", "qk_tanh": "Tanh alone", "key_mlp": "Two-layer key",
    "key_value_mlp": "Two-layer key and value", "tanh_k": "Tanh + two-layer key",
    "tanh_q": "Tanh + two-layer query", "tanh_v": "Tanh + two-layer value",
    "tanh_qk": "Tanh + two-layer query and key", "tanh_kv": "Tanh + two-layer key and value",
    "tanh_qv": "Tanh + two-layer query and value", "tanh_qkv": "Tanh + all three two-layer projections",
}


def paired_differences(scores):
    combined = scores["tanh_k"]
    incremental_key = combined - scores["qk_tanh"]
    return np.column_stack((incremental_key, combined - scores["original"], combined - scores["key_mlp"],
                            incremental_key - (scores["key_mlp"] - scores["original"]),
                            scores["tanh_q"] - scores["original"]))


def evaluate(season, expected):
    folder = ROOT / season
    data_dir = folder / "data"
    data = read_partition(data_dir, "test", ATTENTION_INPUTS)
    ids = data["game_id"]
    if (len(ids) != len(set(ids)) or len(ids) != expected["count"] or
            sha256("\n".join(ids).encode()).hexdigest() != expected["ordered_game_ids_sha256"]):
        raise ValueError(f"Opening games differ from the previous comparison for {season}")
    truth = data["home_win"].astype(bool)
    np.testing.assert_array_equal(truth, data["margin"] > 0)
    manifest = sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    models, results = {}, {}
    for name in (*CONTROLS, *TANH_MLP_VARIANTS):
        run = folder / name
        result = json.loads((run / "result.json").read_text())
        if (result["model"], result["training_seed"], result["data_manifest_sha256"]) != (name, 42, manifest):
            raise ValueError(f"Unexpected training configuration at {run}")
        models[name] = keras.saving.load_model(run / "model.keras", compile=False)
        if name != "original" and models[name].get_layer("coplay_backbone").variant != name:
            raise ValueError(f"Unexpected projection in {run}")
        results[name] = score(models[name], data, ATTENTION_INPUTS)
    sharpness = measure(models, data, pool_ensemble=False, compare_teammate_overlap=True)

    rows, losses, correct = [], {}, {}
    for name, scores in results.items():
        np.testing.assert_allclose(scores["base_logit"], results["original"]["base_logit"], rtol=0, atol=1e-9)
        logits, _, picks = outcome(scores)
        np.testing.assert_allclose(logits, scores["base_logit"] + scores["correction_logit"], rtol=0, atol=1e-9)
        losses[name] = np.logaddexp(0, np.where(truth, -logits, logits))
        if not np.isfinite(losses[name]).all():
            raise ValueError(f"Nonfinite log loss for {season}/{name}")
        correct[name] = (picks == truth).astype(float)
        row = dict(season=season, model=name, n=len(ids), correct=int(correct[name].sum()),
                   accuracy=correct[name].mean(), loss=losses[name].mean(),
                   overlap_peak=sharpness[name]["teammate"]["overlap_only_mean_top_weight"],
                   overlap_max=sharpness[name]["teammate"]["overlap_only_max_weight"],
                   overlap_distance=sharpness[name]["teammate"]["mean_tv_from_overlap"])
        for stage, stats in sharpness[name].items():
            row[stage + "_peak"] = stats["mean_top_weight"]
            row[stage + "_above"] = stats["rows_over_99pct"]
        rows.append(row)
    differences = np.stack((paired_differences(losses), paired_differences(correct)), axis=-1)
    return rows, differences


def paired_intervals(differences):
    """Resample paired games within each season and give each season equal weight."""
    rng = np.random.default_rng(42)
    mean = np.mean([d.mean(axis=0) for d in differences], axis=0)
    draws = np.zeros((4000, *mean.shape))
    for d in differences:
        for start in range(0, len(draws), 250):
            block = draws[start:start + 250]
            indices = rng.integers(len(d), size=(len(block), len(d)))
            block += d[indices].mean(axis=1) / len(differences)
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    return zip(mean, lower, upper, strict=True)


def markdown(rows, differences, previous):
    table = pd.DataFrame(rows)
    means = table.groupby("model", sort=False).mean(numeric_only=True)
    for name in CONTROLS:
        np.testing.assert_allclose(means.loc[name, "loss"], previous["mean_log_loss"][name], atol=1e-6, rtol=0)
    ranked = means.sort_values("loss", kind="stable")
    by_fold = table.set_index(["model", "season"], verify_integrity=True)
    key, original, tanh = (means.loc[name] for name in ("tanh_k", "original", "qk_tanh"))
    improved = (by_fold.loc["tanh_k", "loss"] < by_fold.loc["qk_tanh", "loss"]).sum()
    max_share = table.overlap_max.max()
    bounded_peak = max_share / (max_share + (1 - max_share) * np.exp(-2 * np.sqrt(HEAD_WIDTH)))
    lines = ["# Tanh and two-layer teammate projections", "",
             f"**Tanh with a two-layer key** recorded {key.loss:.4f} mean log loss and {key.accuracy:.2%} "
             f"mean accuracy. Its log loss was below tanh alone in {improved} of {len(FOLDS)} openings "
             f"(tanh alone averaged {tanh.loss:.4f}). The original ridge + co-play model averaged "
             f"{original.loss:.4f} and {original.accuracy:.2%}. The mean largest teammate weight was "
             f"{key.teammate_peak:.2%} with the combined model and {original.teammate_peak:.2%} with the original.", "",
             "The primary comparison adds a two-layer key to the model with tanh on its teammate queries and keys. "
             "The other six combinations explore which projections benefit from extra depth. Each two-layer "
             "projection is a 32-unit dense layer, ReLU, and a 32-unit output layer. The ReLU layer learns a "
             "nonlinear key, and tanh on the final query and key limits how much their dot product can shift "
             "the softmax weights away from each player's share of court time with the query player. "
             "The final value output is linear. Each model has four eight-dimensional heads.", "",
             "All fits used seed 42, the same game tensors and ridge offsets within each fold, and an earlier "
             "validation window for checkpoint selection. Player minutes and court overlap come from completed games. "
             "These three openings previously contributed to architecture selection. "
             "[Original expanding-window comparison](OPENING_FOLDS.md)", "",
             "## Winner prediction on season openings", "",
             "Models are ordered by mean log loss, with equal weight for each opening. "
             "Each season cell gives accuracy, correct picks and log loss.", "",
             "| Teammate projection | Mean log loss | Mean accuracy | " + " | ".join(FOLDS) + " |",
             "| --- | ---: | ---: |" + " ---: |" * len(FOLDS)]
    for name, mean in ranked.iterrows():
        games = by_fold.loc[name].loc[list(FOLDS)]
        cells = [f"{g.accuracy:.2%} ({g.correct}/{g.n}) / {g.loss:.4f}" for g in games.itertuples()]
        lines.append(f"| {LABELS[name]} | {mean.loss:.4f} | {mean.accuracy:.2%} | " + " | ".join(cells) + " |")
    lines += ["", "## Primary two-layer key comparison", "",
              "Changes are paired within each game. Intervals use 4,000 bootstrap resamples within openings, "
              "weight the three seasons equally, and condition on these fits. Negative log-loss changes and positive "
              "accuracy changes favor the combined model. The interaction subtracts the effect of adding a second "
              "key layer to the original model from the effect of adding it to the tanh model.", "",
              "| Contrast | Log-loss change (95% interval) | Accuracy change, pp (95% interval) |",
              "| --- | ---: | ---: |"]
    contrasts = ("Combined minus tanh alone", "Combined minus original", "Combined minus two-layer key alone",
                 "Two-layer key × tanh interaction")
    intervals = list(paired_intervals(differences))
    for label, (mean, lower, upper) in zip(contrasts, intervals[:-1], strict=True):
        lines.append(f"| {label} | {mean[0]:+.4f} ({lower[0]:+.4f}, {upper[0]:+.4f}) | "
                     f"{100*mean[1]:+.2f} ({100*lower[1]:+.2f}, {100*upper[1]:+.2f}) |")
    query_mean, query_lower, query_upper = intervals[-1]
    lines += ["", f"The two-layer query with tanh had the lowest observed mean log loss. Its difference from "
              f"the original was {query_mean[0]:+.4f} (95% interval {query_lower[0]:+.4f} to {query_upper[0]:+.4f}). "
              "This exploratory interval does not adjust for selecting the best of seven combinations.",
              "", "## Attention concentration", "",
              "If a head used shared seconds alone, each eligible teammate would receive a weight proportional "
              f"to their shared time, and the largest weight would average {key.overlap_peak:.2%}. Each player's "
              "own slot on the diagonal is eligible. On the same rows, the mean total variation distance from "
              f"those time shares was {original.overlap_distance:.3f} for the original, {tanh.overlap_distance:.3f} "
              f"for tanh alone, and {key.overlap_distance:.3f} for tanh with a two-layer key. "
              "This distance is the fraction of a head’s weight that must move between players to match their time shares.", "",
              f"Across all measured rows, the largest overlap share was {max_share:.2%}. Tanh bounds the learned "
              "score of an eight-dimensional head between −√8 and +√8. Even if one player received the highest "
              "possible score and every other player the lowest, the weight on that player could reach at most "
              f"{bounded_peak:.2%}. This accounts for the zero teammate rows above 99% in the tanh models.", "",
              "Each cell gives the mean largest attention weight and the percentage of player–head rows "
              "assigning more than 99% to one eligible player. Both teams contribute rows with at least two "
              "eligible players. The mean column weights openings equally. "
              "[Anthony Edwards’s per-head weights](artifacts/opening_folds/tanh_key_edwards.png)", "",
              "| Teammate projection | Measured stage | Mean peak / rows >99% | " + " | ".join(FOLDS) + " |",
              "| --- | --- | ---: |" + " ---: |" * len(FOLDS)]
    for name in ranked.index:
        for stage in ("teammate", "opponent"):
            stats = [means.loc[name], *(by_fold.loc[(name, s)] for s in FOLDS)]
            cells = [f"{r[stage+'_peak']:.2%} / {r[stage+'_above']:.2%}" for r in stats]
            lines.append(f"| {LABELS[name]} | {stage.title()} | " + " | ".join(cells) + " |")
    lines += ["", "## Reproduction", "",
              "Run from the repository root using the prepared historical folds. "
              "[Training environment](MIDSEASON.md#reproduce)", "", "```sh",
              "for season in " + " ".join(FOLDS) + "; do",
              "  for model in " + " ".join(TANH_MLP_VARIANTS) + "; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_fold_fit "
              "--season \"$season\" --model \"$model\"", "  done", "done",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_tanh_report",
              ".venv/bin/python -m experiments.whole_game_capacity.opening_tanh_example", "```", ""]
    return "\n".join(lines)


def main():
    previous = json.loads((ROOT / "selection.json").read_text())
    rows, differences = [], []
    for season in FOLDS:
        print(f"Scoring {season}", flush=True)
        season_rows, delta = evaluate(season, previous["opening_games"][season])
        rows.extend(season_rows)
        differences.append(delta)
    Path(__file__).with_name("OPENING_TANH.md").write_text(markdown(rows, differences, previous))


if __name__ == "__main__":
    main()
