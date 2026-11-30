"""Compare L2 penalties on teammate attention parameters and distributions."""

from pathlib import Path

import keras
import numpy as np
import pandas as pd

from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, build_ridge_coplay_attention, inspect_attention
from ..whole_game_attention_comparison import read_partition
from .midseason_attention import measure
from .opening_asof_data import CURRENT, FOLDS, ROOT as ASOF_ROOT
from .opening_asof_report import cell
from .opening_forward_ridge import ROOT
from .opening_qk_score_gaps import measure_score_gaps, original_encoder_probe
from .opening_tanh_learning_rate_report import evaluate_runs
from .opening_tanh_report import paired_intervals
from .teammate_projection_model import build_projection_hybrid


MODELS = {"original": "Original ridge + co-play", "tanh_q": "Two-layer query + tanh"}
METHODS = {"control": "None", "kernel": "Q/K kernel L2", "probability_weak": "Probability L2 (0.01)",
           "probability": "Probability L2 (0.05)"}
DIRECTORIES = {"control": "forward", "kernel": "forward_qk_l2_0p0001", "probability_weak": "forward_attention_l2_0p01",
               "probability": "forward_attention_l2_0p05"}
RUNS = {(name, method): (f"{DIRECTORIES[method]}/{name}", 0.001, 64)
        for name in MODELS for method in METHODS if name == "original" or method != "probability_weak"}
SHARPNESS = ("mean_top_weight", "rows_over_99pct", "mean_normalized_entropy")
HERE = Path(__file__).resolve().parent
FIGURE = ROOT / FOLDS[-1] / "teammate-attention-l2.png"


def check_model(model, name, method):
    backbone = model.get_layer("coplay_backbone")
    block = backbone.teammate
    np.testing.assert_equal(backbone.teammate_row_l2, {"probability": .05, "probability_weak": .01}.get(method, 0.))
    np.testing.assert_equal(backbone.teammate_qk_l2, 0.0001 if method == "kernel" else 0.)
    qk = {id(weight) for layer in (block.query_projection, block.key_projection)
          for weight in layer.trainable_weights if weight.name == "kernel"}
    if len(qk) != (2 if name == "original" else 3):
        raise ValueError("Unexpected teammate query/key projection kernels")
    for weight in model.trainable_weights:
        value = weight.regularizer
        if method == "kernel" and id(weight) in qk:
            if not isinstance(value, keras.regularizers.L2) or not np.isclose(value.l2, .0001):
                raise ValueError("Unexpected teammate query/key regularizer")
        elif value is not None:
            raise ValueError(f"Unexpected kernel or bias regularizer on {weight.path}")
    scorer_rates = [layer.rate for layer in backbone.scorer.layers if isinstance(layer, keras.layers.Dropout)]
    np.testing.assert_array_equal(scorer_rates, [.25] * 2)
    for stage in (block, backbone.opponent):
        rates = [layer.rate for layer in stage.feed_forward.layers if isinstance(layer, keras.layers.Dropout)]
        np.testing.assert_array_equal([stage.weight_dropout.rate, stage.output_dropout.rate, *rates], [.1] * 4)


def evaluate(season, runs=RUNS):
    outcomes, histories, _ = evaluate_runs(season, runs)
    panel = read_partition(ASOF_ROOT / season / "data", "test", ATTENTION_INPUTS)
    models = {}
    for (name, method), (folder, _, _) in runs.items():
        model = keras.saving.load_model(ROOT / season / folder / "model.keras", compile=False)
        check_model(model, name, method)
        if method != "control":
            history = histories[name, method]
            for objective, predictive in (("objective", "loss"), ("val_objective", "val_loss")):
                if not np.all(np.asarray(history[objective]) > np.asarray(history[predictive])):
                    raise ValueError(f"Expected a positive penalty across the history of {folder}")
        models[name, method] = model
    all_attention = measure(models, panel, pool_ensemble=False)
    teammate = {key: stages["teammate"] for key, stages in all_attention.items()}
    if len({r["head_rows"] for r in teammate.values()}) != 1:
        raise ValueError(f"Head-row counts differ in {season}")
    best_validation = {key: np.r_[h["initial_validation_loss"], h["val_loss"]][h["selected_epoch"]]
                       for key, h in histories.items()}
    gaps, probe = {}, {}
    if season == FOLDS[-1]:
        for key, model in models.items():
            g = measure_score_gaps(model, panel)
            np.testing.assert_allclose(g["mean_peak"], teammate[key]["mean_top_weight"], rtol=0, atol=1e-7)
            if g["rows"] != teammate[key]["head_rows"]:
                raise ValueError("The decomposition and concentration use different rows")
            gaps[key] = g
        if ("original", "control") in models:
            probe = original_encoder_probe(models["original", "control"], panel)
        ridge = keras.saving.load_model(ROOT / season / "ridge/model.keras", compile=False)
        width = panel["home_weights"].shape[1]
        for name in dict.fromkeys(name for name, _ in runs):
            keras.utils.set_random_seed(42)
            if name == "original":
                _, initial = build_ridge_coplay_attention(width, ridge)
            else:
                _, initial = build_projection_hybrid("tanh_q", width, ridge)
            gaps[name, "initial"] = measure_score_gaps(initial, panel)
    return outcomes, best_validation, teammate, gaps, probe


def plot_heads():
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    latest = FOLDS[-1]
    data_dir = ASOF_ROOT / latest / "data"
    games = pd.read_parquet(data_dir / "games.parquet", filters=[("partition", "=", "test")]).sort_values("row")
    game = games.iloc[0]
    panel = read_partition(data_dir, "test", ATTENTION_INPUTS)
    np.testing.assert_equal(panel["game_id"][0], game.game_id)
    inputs = {k: panel[k][:1] for k in ATTENTION_INPUTS}
    roster = pd.read_parquet(data_dir / "rosters.parquet", filters=[("game_id", "=", game.game_id), ("side", "=", "home")])
    roster = roster[roster.weight.gt(0)].sort_values("slot")
    slots = roster.slot.to_numpy()
    np.testing.assert_array_equal(slots, np.flatnonzero(inputs["home_weights"][0] > 0))
    names = pd.read_parquet(CURRENT / "profiles/profiles.parquet", filters=[("player_id", "in", roster.player_id.tolist())],
                            columns=["player_id", "player_name"]).drop_duplicates().set_index("player_id", verify_integrity=True)
    roster_names = names.loc[roster.player_id, "player_name"].tolist()
    short_names = [f"{name[0]}. {name.partition(' ')[2]}" for name in roster_names]
    team = pd.read_parquet(CURRENT / "stints/discovered_games.parquet", filters=[("game_id", "=", game.game_id)],
                           columns=["away_team_abbr", "home_team_abbr"]).iloc[0]
    methods = ("control", "kernel", "probability")
    fig = Figure(figsize=(2.8 * len(methods) + 1.7, 12.1), layout="constrained", facecolor="white")
    axes = fig.subplots(4, len(methods), sharex=True, sharey=True, squeeze=False)
    cmap = LinearSegmentedColormap.from_list("weight", ["#ffffff", "#69b5b1", "#073c50"])
    cmap.set_bad("#d7d9df")
    fig.suptitle(f"Original co-play model · {team.away_team_abbr} at {team.home_team_abbr}\n"
                 f"Home teammate attention · {game.game_date}", fontsize=15)
    for j, method in enumerate(methods):
        folder = ROOT / latest / RUNS["original", method][0]
        model = keras.saving.load_model(folder / "model.keras", compile=False)
        d = inspect_attention(model, inputs)["home_teammate"]
        valid = np.asarray(d["pair_mask"])[0][np.ix_(slots, slots)]
        weights = np.asarray(d["attention_weights"])[0][:, slots][:, :, slots]
        for i, ax in enumerate(axes[:, j]):
            image = ax.imshow(np.ma.masked_where(~valid, weights[i]), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks(np.arange(len(slots)), labels=short_names, rotation=65, ha="right")
            ax.set_yticks(np.arange(len(slots)), labels=short_names)
            ax.tick_params(length=0, labelsize=7)
            if i == 0:
                ax.set_title({"control": "Unpenalized", "kernel": "Q/K kernel L2 (0.0001)",
                              "probability": "Probability L2 (0.05)"}[method], fontsize=11)
            if j == 0:
                ax.set_ylabel(f"Head {i+1} · query")
            if i == 3:
                ax.set_xlabel("Teammate read")
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=.42, aspect=32, pad=.02)
    bar.set_ticks([0, .5, 1], labels=["0%", "50%", "100%"])
    bar.set_label("Attention assigned")
    fig.savefig(FIGURE, dpi=180)
    return ", ".join(roster_names)


def report(results, roster):
    latest, earlier = FOLDS[-1], FOLDS[:-1]
    original = {method: results[latest][2]["original", method]["mean_top_weight"] for method in METHODS}
    lines = [
        "# L2 penalties on teammate attention", "",
        f"On the {latest} opening, the original model’s largest teammate weight averaged "
        f"**{original['control']:.2%}** without a penalty, **{original['kernel']:.2%}** with "
        f"L2 on its query/key projection parameters, and **{original['probability_weak']:.2%}** or "
        f"**{original['probability']:.2%}** with direct probability penalty coefficients 0.01 or 0.05.", "",
        "The two architectures use four teammate attention heads. The original has linear query and key "
        "projections. The second model adds a hidden layer to the query and applies tanh at the output of "
        "both projections. Both add log shared-court-time share to the scaled dot product before masking "
        "and applying softmax. The analysis uses actual player minutes and observed court overlap from completed games.", "",
        "The kernel penalty adds 0.0001 times the sum of squared teammate query and key kernel parameters to "
        "training loss. For the two-layer query this includes both query kernels. The probability penalty "
        "adds its coefficient times the mean sum of squared teammate weights after softmax and before dropout. The mean "
        "covers heads and active players on both teams with two or more eligible keys. With K eligible "
        "players, the row term is 1/K for a uniform distribution and 1 when all weight goes to one player. "
        "Each run uses seed 42, Adam at 0.001, "
        "batch size 64, 25% scorer dropout, the same chronological ridge offsets and the same games. "
        "Checkpoint selection and the reported log losses use predictive binary cross-entropy. "
        "These season openings have appeared in previous experiments. The 0.01 original-model probability penalty "
        "was added after examining the 0.05 result.", "",
        "## Winner prediction", "",
        "Historical means give the three earlier openings equal weight. Each season cell gives correct "
        "picks, accuracy and log loss.", "",
        "| Architecture | Penalty | Earlier mean best validation loss | Earlier opening accuracy / loss | "
        + " | ".join(FOLDS) + " |",
        "| --- | --- | ---: | ---: |" + " ---: |" * len(FOLDS),
    ]
    for key in RUNS:
        scores = [results[s][0][key] for s in FOLDS]
        acc, loss = np.mean([m.mean(axis=0) for m in scores[:-1]], axis=0)
        val = np.mean([results[s][1][key] for s in earlier])
        lines.append(f"| {MODELS[key[0]]} | {METHODS[key[1]]} | {val:.4f} | {acc:.2%} / {loss:.4f} | "
                     + " | ".join(map(cell, scores)) + " |")
    confident_errors = {method: int(np.sum(results[latest][0]["original", method][:, 1] > np.log(10)))
                        for method in METHODS}
    lines += ["", "On the latest opening, the original model gave its incorrect pick over 90% probability on "
              f"{confident_errors['control']} games without a penalty, {confident_errors['kernel']} with the "
              f"kernel penalty, {confident_errors['probability_weak']} with the 0.01 probability penalty and "
              f"{confident_errors['probability']} with the 0.05 probability penalty. Each such game contributes "
              "more than 2.30 to the sum of game log losses.", "",
              "## Teammate attention concentration", "",
              "Each cell gives **mean largest weight / percentage of rows above 99% / mean normalized entropy**. "
              "Rows include each active player in each of four heads, across both teams, with at least two eligible "
              "keys. Entropy ranges from 0 for weight on a single player to 1 for equal weight across eligible "
              "players. Calculations use the pre-dropout inference weights.", "",
              "| Architecture | Penalty | Earlier equal-season mean | " + " | ".join(FOLDS) + " |",
              "| --- | --- | ---: |" + " ---: |" * len(FOLDS)]
    for key in RUNS:
        measures = np.array([[results[s][2][key][metric] for metric in SHARPNESS] for s in FOLDS])
        cells = [f"{peak:.2%} / {high:.2%} / {entropy:.3f}" for peak, high, entropy
                 in [measures[:-1].mean(axis=0), *measures]]
        lines.append(f"| {MODELS[key[0]]} | {METHODS[key[1]]} | " + " | ".join(cells) + " |")
    n = results[latest][2]["original", "control"]["head_rows"]
    lines += ["", "## Where the 2026–27 scores concentrate", "",
              f"The score gap is the difference between the two largest combined scores on each of {n:,} player–head "
              "rows. The learned-only column recomputes softmax from the scaled query–key dot products. The overlap-only "
              "column uses the recorded shared-time shares. Both keep the same eligible players. The kernel norm is the "
              "square root of the sum of squared parameters across the teammate query and key kernels. The initial "
              "rows reconstruct each architecture at the training seed before the first update, with the same "
              "game inputs and frozen ridge.", "",
              "| Architecture | Penalty | Q/K kernel norm | Median Q / K activation norms | Median score gap | 90th percentile gap | "
              "Full mean peak | Learned-only mean peak | Overlap-only mean peak |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in MODELS:
        for method in ("initial", *(method for model, method in RUNS if model == name)):
            g = results[latest][3][name, method]
            label = "Initial weights" if method == "initial" else METHODS[method]
            lines.append(f"| {MODELS[name]} | {label} | {g['qk_kernel_norm']:.2f} | "
                     f"{g['median_q_norm']:.2f} / {g['median_k_norm']:.2f} | {g['median_gap']:.2f} "
                     f"| {g['p90_gap']:.2f} | {g['mean_peak']:.2%} | {g['mean_content_only_peak']:.2%} | "
                         f"{g['mean_overlap_only_peak']:.2%} |")
    row_terms = results[latest][3]
    lines += ["", "On the latest opening the mean squared row norm, the directly penalized quantity, changed "
              f"from {row_terms['original', 'control']['mean_row_l2']:.3f} to "
              f"{row_terms['original', 'probability']['mean_row_l2']:.3f} for the original architecture and "
              f"from {row_terms['tanh_q', 'control']['mean_row_l2']:.3f} to "
              f"{row_terms['tanh_q', 'probability']['mean_row_l2']:.3f} for the query model when adding the "
              "probability penalty."]
    probe = results[latest][4]
    lines += ["", "Swapping the original model’s trained layers back to their seed-42 initial weights "
              "isolates how each layer affects the attention calculation with fixed game inputs. The mean "
              f"peak was {probe['both_initial']['mean_peak']:.2%} with both layers at initialization, "
              f"{probe['trained_encoder']['mean_peak']:.2%} with the trained player-feature projection and "
              f"initial Q/K, {probe['trained_qk']['mean_peak']:.2%} with the initial player projection and "
              f"trained Q/K, and {probe['both_trained']['mean_peak']:.2%} with both trained. These swaps "
              "describe the fitted checkpoint and its original initialization.", "",
              f"![Home teammate weights from the first game of the {latest} opening]({FIGURE.relative_to(HERE)})", "",
              "The fixed example uses the first home roster in the opening. Gray marks pairs that shared no court time. "
              "Rows distribute weight across eligible columns, including self. Head numbers follow each checkpoint’s "
              "native order and individual heads may take on different roles after retraining.", "",
              f"The rows and columns, in order, are {roster}.", "",
              "## Paired differences from the unpenalized architecture", "",
              "Positive accuracy change and negative log-loss change favor the penalty. The 95% intervals use 4,000 "
              "paired bootstrap samples of games within openings, with the fitted checkpoints held fixed.", "",
              "| Architecture | Penalty | Openings | Accuracy change, percentage points (95% interval) | "
              "Log-loss change (95% interval) |", "| --- | --- | --- | ---: | ---: |"]
    for name, method in RUNS:
        if method == "control":
            continue
        for label, seasons in (("Earlier three", earlier), (latest, (latest,))):
            deltas = [results[s][0][name, method] - results[s][0][name, "control"] for s in seasons]
            (acc, lo_a, hi_a), (loss, lo_l, hi_l) = paired_intervals(deltas)
            lines.append(f"| {MODELS[name]} | {METHODS[method]} | {label} | {100*acc:+.2f} "
                         f"({100*lo_a:+.2f}, {100*hi_a:+.2f}) | {loss:+.4f} ({lo_l:+.4f}, {hi_l:+.4f}) |")
    lines += ["", "## Reproduction", "",
              "Use the prepared data and unpenalized fits from the "
              "[chronological ridge comparison](OPENING_FORWARD_RIDGE.md#reproduction).", "", "```sh",
              "export PYTHONPATH=project_demo TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
              "for season in " + " ".join(FOLDS) + "; do", "  for model in original tanh_q; do",
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model "$model" --teammate-qk-l2 0.0001',
              "    .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model "$model" --teammate-row-l2 0.05',
              "  done", "  .venv/bin/python -m experiments.whole_game_capacity.opening_forward_fit "
              '--season "$season" --policy forward --model original --teammate-row-l2 0.01',
              "done", ".venv/bin/python -m experiments.whole_game_capacity.opening_qk_l2_report", "```"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    measured = {season: evaluate(season) for season in FOLDS}
    (HERE / "OPENING_QK_L2.md").write_text(report(measured, plot_heads()))
