"""Describe learned prototype occupancy, pre-pooling stint counts and saved scores."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from experiments.stints_unfiltered_bce.train import digest, read_json, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _score(values, examples, label):
    require(isinstance(values, dict) and values.get("examples") == examples,
            f"{label}: prediction cohort size differs")
    for metric in ("bce", "decisive_accuracy"):
        value = values.get(metric)
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
                f"{label}: invalid {metric}")
    require(values["bce"] >= 0 and 0 <= values["decisive_accuracy"] <= 1,
            f"{label}: invalid probability metrics")
    return values


def _aligned_predictions(before, after):
    if not before.exists() or not after.exists():
        return
    with np.load(before, allow_pickle=False) as baseline, np.load(after, allow_pickle=False) as candidate:
        for key in ("row_indices", "target"):
            require(key in baseline.files and key in candidate.files
                    and np.array_equal(baseline[key], candidate[key]), "Baseline and VQ test predictions differ in cohort")


def discover(run_root):
    root = Path(run_root).resolve()
    matrix = read_json(root/"matrix.json")
    profile_count = matrix["profile_count"]
    require(isinstance(profile_count,int) and not isinstance(profile_count,bool) and profile_count>0
            and matrix["config"].get("num_prototypes") == profile_count and matrix.get("profile_width") == 32,
            "Require a consistent positive prototype count and 32D profile width")
    seeds = matrix["seeds"]
    require(bool(seeds) and len(seeds) == len(set(seeds)) and matrix["expected_runs"] == len(seeds),
            "Require the complete declared VQ study")
    require({path.parent.name for path in root.glob("seed_*/metrics.json")} == {f"seed_{seed}" for seed in seeds},
            "Complete every declared VQ fit before reporting")
    parent_root = Path(matrix["parent_model_root"])
    selection_path = parent_root/"selection.json"
    selection = read_json(selection_path)
    if "baseline_selection_sha256" in matrix:
        require(digest(selection_path) == matrix["baseline_selection_sha256"], "Baseline selection changed")
    continuous_path = parent_root/"encoder_uniqueness/summary.json"
    continuous = ({row["seed"]: row for row in read_json(continuous_path)["seeds"]}
                  if continuous_path.exists() else {})
    rows = []
    for seed in seeds:
        directory = root/f"seed_{seed}"
        config, metrics, audit = [read_json(directory/name) for name in ("config.json", "metrics.json", "combinations.json")]
        parent = parent_root/selection["selected_configuration"]/f"seed_{seed}"
        expected_training = matrix["config"] | dict(seed=seed)
        require(config.get("training") == expected_training and config.get("sample_unit") == "stint"
                and config.get("profile_count") == profile_count and config.get("profile_feature_count") == 32
                and config.get("model_config",{}).get("num_prototypes") == profile_count
                and config.get("model_config",{}).get("embedding_dim") == 32
                and config.get("uses_fixed_player_statistics") is True and config.get("uses_player_ids") is False
                and config.get("context_features") == [] and config.get("duration_input") is False
                and config.get("warm_start") is True and config.get("checkpoint_metric") == "dev_bce"
                and config.get("test_used_during_training") is False,
                "VQ architecture, training or input provenance differs")
        require(config.get("parent_checkpoint_sha256") == selection["checkpoint_sha256"][str(seed)]
                and digest(parent/"best.pt") == config["parent_checkpoint_sha256"], "Frozen baseline initialization changed")
        require(audit.get("checkpoint_sha256") == digest(directory/"best.pt")
                and audit.get("labels_loaded") is False and audit.get("pooling_executed") is False
                and audit.get("best_epoch") == metrics.get("best_epoch"), "Pre-pooling audit is not bound to the selected VQ checkpoint")
        for name, exported in audit.get("representation_exports", {}).items():
            require(name in {"profile_assignments.npy", "codebook.npy"}
                    and digest(directory/name) == exported["sha256"], "Frozen representation export changed")
            expected_shape = [profile_count,32] if name == "codebook.npy" else [audit["profile_rows"]]
            require(exported.get("shape") == expected_shape,"Frozen representation export shape differs")
        for name, expected_hash in config["input_sha256"].items():
            require(audit["input_sha256"].get(name) == expected_hash, "VQ fit and representation audit inputs differ")
        raw, quantized = audit["original_unique_stints"], audit["distinct_stint_combinations"]
        require(audit["num_prototypes"] == profile_count and 0 < audit["distinct_quantized_vectors"] <= profile_count
                and 0 < quantized <= raw <= audit["examples"]
                and audit["unique_stints"] == quantized and audit["distinct_inputs_merged"] == raw-quantized
                and audit["occupied_prototypes_in_train"] == profile_count,
                "Invalid prototype occupancy or combination counts")
        require(sum(audit["profile_counts_per_prototype"]) == audit["profile_rows"]
                and len(audit["profile_counts_per_prototype"]) == profile_count
                and sum(audit["player_slot_counts_per_prototype"]) == 10*audit["examples"],
                "Prototype counts do not retain all players and stints")
        evaluated = metrics.get("test_evaluated")
        require(isinstance(evaluated, bool) and evaluated == ("test" in metrics), "Incomplete VQ test status")
        baseline_metrics = read_json(parent/"metrics.json")
        scores, references = {}, {}
        for partition in ("train", "dev", "test"):
            count = audit["per_split"][partition]["examples"]
            if partition in metrics:
                scores[partition] = _score(metrics[partition]["model"], count, f"{directory}/{partition}")
            if partition in baseline_metrics:
                references[partition] = _score(baseline_metrics[partition]["model"], count, f"{parent}/{partition}")
            elif partition == "test" and (parent/"test_metrics.json").exists():
                references[partition] = _score(read_json(parent/"test_metrics.json")["model"], count, f"{parent}/{partition}")
        if evaluated:
            _aligned_predictions(parent/"test_predictions.npz", directory/"test_predictions.npz")
        continuous_count = None
        if seed in continuous:
            prior = continuous[seed]
            require(prior["checkpoint_sha256"] == config["parent_checkpoint_sha256"]
                    and prior["stages"]["input_507"]["unique_stints"] == raw,
                    "Original continuous-encoder audit uses another checkpoint or cohort")
            continuous_count = prior["stages"]["relu_32"]["unique_stints"]
        rows.append(dict(seed=seed, directory=directory, config=config, metrics=metrics, audit=audit,
                         continuous_unique_stints=continuous_count, scores=scores, baseline_scores=references))
    require(sum(row["metrics"]["test_evaluated"] for row in rows) in (0, len(rows)),
            "Complete all frozen VQ test evaluations before reporting")
    return matrix, rows


def _aggregate(rows, source):
    result = {}
    for partition in ("train", "dev", "test"):
        values = [row[source][partition] for row in rows if partition in row[source]]
        result[partition] = dict(seed_count=len(values))
        for metric in ("bce", "decisive_accuracy"):
            scores = [value[metric] for value in values]
            result[partition][metric+"_mean"] = float(np.mean(scores)) if scores else None
            result[partition][metric+"_std"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
    return result


def _fmt(value, percent=False):
    return "—" if value is None else f"{100*value:.2f}%" if percent else f"{value:.6f}"


def _previous_prototypes(root,matrix,rows):
    """Compare the new recipe with the frozen sibling VQ32 study, when available."""
    reference_root = root.parent/"vq32"
    if matrix["profile_count"] == 32 or not (reference_root/"matrix.json").exists():
        return None
    previous_matrix,previous_rows = discover(reference_root)
    require(previous_matrix["profile_count"] == 32 and previous_matrix["seeds"] == matrix["seeds"]
            and previous_matrix["profile_width"] == matrix["profile_width"]
            and previous_matrix["data_dir"] == matrix["data_dir"]
            and previous_matrix["parent_model_root"] == matrix["parent_model_root"]
            and previous_matrix["baseline_selection_sha256"] == matrix["baseline_selection_sha256"]
            and {key:value for key,value in previous_matrix["config"].items() if key != "num_prototypes"}
                == {key:value for key,value in matrix["config"].items() if key != "num_prototypes"},
            "The VQ32 reference differs beyond prototype count")
    previous_index = {row["seed"]:row for row in previous_rows}
    comparisons = []
    for row in rows:
        before = previous_index[row["seed"]]
        require(before["config"]["input_sha256"] == row["config"]["input_sha256"]
                and before["config"]["parent_checkpoint_sha256"] == row["config"]["parent_checkpoint_sha256"]
                and before["audit"]["input_sha256"] == row["audit"]["input_sha256"]
                and before["audit"]["examples"] == row["audit"]["examples"]
                and before["audit"]["original_unique_stints"] == row["audit"]["original_unique_stints"],
                "The VQ32 comparison uses different cohorts or initialization")
        if before["metrics"]["test_evaluated"] and row["metrics"]["test_evaluated"]:
            _aligned_predictions(before["directory"]/"test_predictions.npz",row["directory"]/"test_predictions.npz")
        old,new = [value["audit"]["distinct_stint_combinations"] for value in (before,row)]
        comparisons.append(dict(seed=row["seed"],previous_unique_stints=old,candidate_unique_stints=new,
            additional_inputs_merged=old-new,additional_reduction_fraction=1-new/old))
    previous,current = _aggregate(previous_rows,"scores"),_aggregate(rows,"scores")
    require(previous["dev"]["seed_count"] == current["dev"]["seed_count"] == len(matrix["seeds"]),
            "Complete dev scores for both prototype counts")
    chosen = min(((previous["dev"]["bce_mean"],32),(current["dev"]["bce_mean"],matrix["profile_count"])))[1]
    return dict(reference_root=str(reference_root),reference_profile_count=32,
        candidate_profile_count=matrix["profile_count"],per_seed=comparisons,
        performance=dict(previous=previous,candidate=current),selection_metric="mean dev BCE",
        dev_selected_profile_count=chosen,
        test_bce_change=(current["test"]["bce_mean"]-previous["test"]["bce_mean"]
            if current["test"]["bce_mean"] is not None and previous["test"]["bce_mean"] is not None else None),
        test_accuracy_change=(current["test"]["decisive_accuracy_mean"]-previous["test"]["decisive_accuracy_mean"]
            if current["test"]["decisive_accuracy_mean"] is not None and previous["test"]["decisive_accuracy_mean"] is not None else None))


def run(run_root):
    root = Path(run_root).resolve()
    matrix, rows = discover(root)
    baseline, quantized = _aggregate(rows, "baseline_scores"), _aggregate(rows, "scores")
    counts = []
    for row in rows:
        audit = row["audit"]
        counts.append(dict(seed=row["seed"], best_epoch=row["metrics"]["best_epoch"],
            occupied_training_prototypes=audit["occupied_prototypes_in_train"],
            occupied_all_profile_prototypes=audit["occupied_prototypes"],
            distinct_quantized_vectors=audit["distinct_quantized_vectors"],
            original_unique_stints=audit["original_unique_stints"],
            continuous_unique_stints=row["continuous_unique_stints"],
            quantized_unique_stints=audit["distinct_stint_combinations"],
            distinct_code_combinations=audit["distinct_code_stint_combinations"],
            distinct_inputs_merged=audit["distinct_inputs_merged"],
            reduction_fraction=audit["fraction_distinct_inputs_merged"],
            test_fraction_seen_in_train=audit["per_split"]["test"]["fraction_seen_in_train"],
            quantized_distinct_lineups=audit["distinct_lineups_either_side"],
            test_bce=row["scores"].get("test", {}).get("bce"),
            test_decisive_accuracy=row["scores"].get("test", {}).get("decisive_accuracy")))
    summary = dict(run_count=len(rows), test_evaluated_runs=sum(row["metrics"]["test_evaluated"] for row in rows),
        profile_count=matrix["profile_count"],profile_width=matrix["profile_width"],
        counting_scope="five individual quantized vectors per side, before team pooling; unordered players, ordered home/away",
        model_selection="previous dev-selected baseline initialization; VQ checkpoints selected by dev BCE",
        counts=counts, performance=dict(baseline=baseline, quantized=quantized),
        mean_reduction_fraction=float(np.mean([row["reduction_fraction"] for row in counts])),
        test_bce_change=(quantized["test"]["bce_mean"]-baseline["test"]["bce_mean"]
                         if quantized["test"]["bce_mean"] is not None and baseline["test"]["bce_mean"] is not None else None),
        test_accuracy_change=(quantized["test"]["decisive_accuracy_mean"]-baseline["test"]["decisive_accuracy_mean"]
                              if quantized["test"]["decisive_accuracy_mean"] is not None and baseline["test"]["decisive_accuracy_mean"] is not None else None),
        previous_prototypes_comparison=_previous_prototypes(root,matrix,rows))
    write_json(root/"summary.json", summary)
    with (root/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    with (root/"prototype_usage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "prototype", "profile_rows", "training_profile_rows", "player_slots"])
        writer.writeheader()
        for row in rows:
            audit = row["audit"]
            for code in range(matrix["profile_count"]):
                writer.writerow(dict(seed=row["seed"], prototype=code,
                    profile_rows=audit["profile_counts_per_prototype"][code],
                    training_profile_rows=audit["train_profile_counts_per_prototype"][code],
                    player_slots=audit["player_slot_counts_per_prototype"][code]))
    _markdown(root, matrix, rows, counts, summary)
    return summary | dict(results=str(root/"RESULTS.md"))


def _markdown(root, matrix, rows, counts, summary):
    config = matrix["config"]
    count_profiles = matrix["profile_count"]
    lines = [f"# {count_profiles} learned player profiles: distinct stint combinations", "",
        f"Each player starts with **507 fixed statistics**. The shared 507→64 ReLU→32 ReLU encoder chooses the nearest of **{count_profiles} trainable 32D prototype vectors**. The scorer receives hard prototype vectors; players assigned the same prototype have exactly the same representation before pooling. No learned player-ID table is used.", "",
        "## Distinct combinations before pooling", "",
        "Every row retains **120,086 original unfiltered stints**. These are the same source stints as the earlier **110,278 distinct-input** audit, not the later ≥60-second six-season cohort. A combination consists of two unordered multisets of **five individual player vectors**, retaining multiplicity and home/away orientation. No team means are used to count equality. Each trained seed has its own codebook; counts are reported separately and are not merged across models.", "",
        "| Seed | Best epoch | Training prototypes used | Distinct quantized profile vectors | Original distinct stints | Continuous 32D encoder | After hard quantization | Reduction from original | Test rows whose combination appeared in train |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for count in counts:
        continuous = "—" if count["continuous_unique_stints"] is None else f"{count['continuous_unique_stints']:,}"
        lines.append(f"| {count['seed']} | {count['best_epoch']} | {count['occupied_training_prototypes']}/{count_profiles} | {count['distinct_quantized_vectors']} | {count['original_unique_stints']:,} | {continuous} | {count['quantized_unique_stints']:,} | {count['reduction_fraction']:.2%} | {count['test_fraction_seen_in_train']:.2%} |")
    lines += ["", "The continuous-encoder column uses the matching original baseline checkpoint when its saved encoder audit is available. Hard assignment deliberately shares representations. Fewer combinations create shared estimates, not additional independent observations; greater train/test combination overlap alone does not demonstrate better prediction.", "",
        "## Training and checkpoint protocol", "",
        f"Training uses the three existing random split/preprocessing/initialization seeds {matrix['seeds']}. Each run warm-starts the encoder and comparison head from the previously frozen, dev-selected `config_02` baseline of the same seed. The {count_profiles}-entry codebook is initialized by K-means using only distinct player-profile rows present in training stints. The encoder, comparison head and codebook then learn jointly. Hard lookup uses a straight-through encoder gradient, with codebook MSE and commitment MSE (coefficient {config['commitment']:g}) accompanying equal-stint BCE.", "",
        f"Adam learning rate {config['learning_rate']:g}, batch {config['batch_size']}, at most {config['epochs']} epochs, patience {config['patience']}, min_delta {config['min_delta']:g}. Encoder/scorer matrix L2 is {config['l2']:g}; the codebook has no L2. Unused prototypes are reseeded from training vectors only after each epoch, with corresponding Adam moments reset. This avoids retaining unused nominal profiles; the selected checkpoints' actual occupancy is reported above. Checkpoint selection uses **dev BCE**, excluding the auxiliary VQ term. All selected VQ checkpoints freeze before this study's final test evaluation and representation counting.", "",
        "Fixed statistics, preprocessing and partition assignments are retained. No stint-duration input, duration filter, player IDs, starting context or extra target is added. The prediction target remains expected outcome credit: loss=0, tie=0.5, win=1. Five hard player vectors are averaged per team only after the representations counted above.", "",
        "## Saved predictive performance", "",
        "Means ± sample standard deviations across the three saved seeds. These seeds change random partitions as well as initialization. Accuracy uses decisive stints only; tied targets remain in BCE. These are per-fit metrics, not ensemble scores or uncertainty intervals.", "",
        "| Model | Train BCE | Dev BCE | Test BCE | Decisive test accuracy |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("baseline", "Original continuous fixed-statistics MLP"), ("quantized", f"{count_profiles} learned hard player prototypes")):
        values = summary["performance"][key]
        bce, accuracy = values["test"]["bce_mean"], values["test"]["decisive_accuracy_mean"]
        bce_text = _fmt(bce)
        accuracy_text = _fmt(accuracy, True)
        if values["test"]["bce_std"] is not None:
            bce_text += " ± "+_fmt(values["test"]["bce_std"])
        if values["test"]["decisive_accuracy_std"] is not None:
            accuracy_text += f" ± {100*values['test']['decisive_accuracy_std']:.2f} pp"
        lines.append(f"| {label} | {_fmt(values['train']['bce_mean'])} | {_fmt(values['dev']['bce_mean'])} | {bce_text} | {accuracy_text} |")
    if summary["test_bce_change"] is not None:
        lines += ["", f"VQ minus original baseline: test BCE **{summary['test_bce_change']:+.6f}**, decisive accuracy **{100*summary['test_accuracy_change']:+.3f} percentage points**. These descriptive differences are not confidence intervals. Quantization plus warm-start fine-tuning changes the full training recipe, so this comparison does not isolate a causal effect of quantization alone."]
    else:
        lines += ["", "Final test evaluation is deferred; train/dev scores and representation counts are available."]
    prior = summary["previous_prototypes_comparison"]
    if prior:
        lines += ["", "## Comparison with 32 learned profiles", "",
            "The sibling 32-profile study uses the same source hashes, seeds, baseline initialization, profile width and training settings. Only the codebook size changes. Counts remain before pooling, with within-team player order ignored and home/away orientation retained.", "",
            f"| Seed | 32 profiles | {count_profiles} profiles | Additional combinations merged | Reduction against 32 profiles |",
            "| --- | ---: | ---: | ---: | ---: |"]
        for comparison in prior["per_seed"]:
            lines.append(f"| {comparison['seed']} | {comparison['previous_unique_stints']:,} | {comparison['candidate_unique_stints']:,} | {comparison['additional_inputs_merged']:,} | {comparison['additional_reduction_fraction']:.2%} |")
        lines += ["", "| Profile count | Mean dev BCE | Mean test BCE | Mean decisive test accuracy |",
            "| --- | ---: | ---: | ---: |"]
        for name,number in (("previous",32),("candidate",count_profiles)):
            values = prior["performance"][name]
            lines.append(f"| {number} | {_fmt(values['dev']['bce_mean'])} | {_fmt(values['test']['bce_mean'])} | {_fmt(values['test']['decisive_accuracy_mean'],True)} |")
        lines += ["", f"Mean dev BCE selects **{prior['dev_selected_profile_count']} profiles** among these two recipes. Test results do not select the codebook size. These are descriptive comparisons across the fitted seeds, not uncertainty intervals."]
    if all(row["audit"].get("representation_exports") for row in rows):
        lines += ["", "## Learned profiles and assignments", "",
            f"Each `codebook.npy` contains the **{count_profiles}×32 learned prototype features**, with prototype IDs 0–{count_profiles-1} in row order. Each `profile_assignments.npy` contains one integer prototype ID for every row of that seed's prepared `profiles.npy`; it preserves the original profile-row alignment. These are frozen checkpoint exports, not fitted summaries of test outcomes.", ""]
        for row in rows:
            seed = row["seed"]
            lines.append(f"- Seed {seed}: [learned {count_profiles}-profile codebook](seed_{seed}/codebook.npy) · [player-profile assignments](seed_{seed}/profile_assignments.npy)")
    lines += ["", "## Scope", "",
        "Prototype features are learned latent attributes, not automatically interpretable basketball roles. Assignment counts show how the codebook is used, while predictive metrics determine whether that sharing is useful. Counts include held-out lineup identities only after fitting; the counting code never loads outcome arrays or executes team pooling. The scorer is evaluated separately for the performance table.", "",
        "All source statistics are retrospective same-season profiles, and the random stint partitions can share games across boundaries. The same test cohort has already been used in exploratory studies. These results do not establish future-game forecasting or a performance ceiling.", "",
        "[Machine-readable summary](summary.json) · [Per-seed comparison](comparison.csv) · [Prototype usage](prototype_usage.csv)", ""]
    (root/"RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.run_root)
    print({name:result[name] for name in ("run_count", "test_evaluated_runs", "results")})


if __name__ == "__main__":
    main()
