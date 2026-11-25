"""Label-free counts of quantized five-vs-five stint inputs before team pooling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.stints_unfiltered_bce.encoder_uniqueness import load_lineups
from experiments.stints_unfiltered_bce.input_conflicts import identity_groups
from experiments.stints_unfiltered_bce.train import digest, load_profiles, provenance


SPLITS = ("train", "dev", "test")


def _canonical_keys(home, away):
    """Keep five entries, including multiplicity, separately on each side."""
    return np.concatenate((np.sort(home, axis=1), np.sort(away, axis=1)), axis=1)


def _group_counts(keys, split_codes):
    unique, ids, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    training_ids = np.unique(ids[split_codes == 0])
    per_split = {}
    for code, name in enumerate(SPLITS):
        current = ids[split_codes == code]
        seen = int(np.isin(current, training_ids).sum())
        per_split[name] = dict(examples=int(len(current)), unique_stints=int(len(np.unique(current))),
            rows_seen_in_train=seen, fraction_seen_in_train=seen/len(current) if len(current) else None)
    return dict(unique_stints=int(len(unique)), distinct_stint_combinations=int(len(unique)),
        repeated_groups=int(np.sum(counts > 1)), rows_in_repeated_groups=int(counts[counts > 1].sum()),
        maximum_group_size=int(counts.max()), per_split=per_split)


def summarize_assignments(assignments, home, away, split_codes, num_prototypes=32):
    """Count prototype-ID combinations without consulting stint outcomes.

    Exact duplicate codebook vectors can make fewer distinct vector combinations
    than prototype-ID combinations. ``audit_profiles`` reports that distinction.
    """
    assignments, home, away, codes = [np.asarray(value) for value in (assignments, home, away, split_codes)]
    if (isinstance(num_prototypes, bool) or not isinstance(num_prototypes, (int, np.integer))
            or num_prototypes < 1 or assignments.ndim != 1 or not len(assignments)
            or not np.issubdtype(assignments.dtype, np.integer)
            or np.any(assignments < 0) or np.any(assignments >= num_prototypes)):
        raise ValueError("Require integer profile assignments in the prototype codebook range")
    if (home.ndim != 2 or home.shape != away.shape or home.shape[1] != 5 or not len(home)
            or any(not np.issubdtype(value.dtype, np.integer) for value in (home, away))
            or any(np.any(value < 0) or np.any(value >= len(assignments)) for value in (home, away))):
        raise ValueError("Require aligned five-player profile indices for both teams")
    if (codes.shape != (len(home),) or not np.issubdtype(codes.dtype, np.integer)
            or not np.isin(codes, (0, 1, 2)).all()):
        raise ValueError("Require aligned train/dev/test membership")
    home_codes, away_codes = assignments[home], assignments[away]
    keys = _canonical_keys(home_codes, away_codes)
    result = _group_counts(keys, codes)
    profile_counts = np.bincount(assignments, minlength=num_prototypes)
    all_slots = np.concatenate((home_codes.ravel(), away_codes.ravel()))
    slot_counts = np.bincount(all_slots, minlength=num_prototypes)
    used_profiles = np.unique(np.concatenate((home.ravel(), away.ravel())))
    training_profiles = np.unique(np.concatenate((home[codes == 0].ravel(), away[codes == 0].ravel())))
    result.update(examples=int(len(home)), num_prototypes=int(num_prototypes),
        profile_rows=int(len(assignments)), profiles_used_in_stints=int(len(used_profiles)),
        occupied_prototypes=int(np.count_nonzero(profile_counts)),
        occupied_prototypes_in_stints=int(np.count_nonzero(slot_counts)),
        occupied_prototypes_in_train=int(len(np.unique(assignments[training_profiles]))),
        profile_counts_per_prototype=profile_counts.tolist(),
        used_profile_counts_per_prototype=np.bincount(assignments[used_profiles], minlength=num_prototypes).tolist(),
        train_profile_counts_per_prototype=np.bincount(assignments[training_profiles], minlength=num_prototypes).tolist(),
        player_slot_counts_per_prototype=slot_counts.tolist(),
        distinct_home_lineups=int(len(np.unique(keys[:, :5], axis=0))),
        distinct_away_lineups=int(len(np.unique(keys[:, 5:], axis=0))),
        distinct_lineups_either_side=int(len(np.unique(np.concatenate((keys[:, :5], keys[:, 5:])), axis=0))),
        distinct_profile_id_stint_combinations=int(len(np.unique(_canonical_keys(home, away), axis=0))),
        scope="five individual prototype IDs per team, before pooling; unordered players, ordered home/away")
    return result


def audit_profiles(model, profiles, arrays):
    """Count original and quantized inputs for a frozen encoder/codebook."""
    profiles = np.asarray(profiles)
    if (profiles.dtype != np.float32 or profiles.ndim != 2 or not len(profiles)
            or profiles.shape[1] != 507 or not np.isfinite(profiles).all()):
        raise ValueError("Require finite float32 507-feature player profiles")
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        with torch.inference_mode():
            assignments, vectors = model.encode_assignments(torch.as_tensor(profiles, device=device))
        assignments = assignments.detach().cpu().numpy()
        vectors = vectors.detach().cpu().numpy()
    finally:
        model.train(was_training)
    if (vectors.ndim != 2 or len(vectors) != len(profiles) or not np.isfinite(vectors).all()
            or assignments.shape != (len(profiles),)):
        raise ValueError("Invalid quantized profile representations")
    home, away, codes = [arrays[name] for name in ("home_indices", "away_indices", "split_codes")]
    result = summarize_assignments(assignments, home, away, codes, model.config["num_prototypes"])
    raw_keys, _, raw_profile_count = identity_groups(profiles, home, away)
    vector_keys, vector_ids, unique_vectors = identity_groups(vectors, home, away)
    vector_counts = _group_counts(vector_keys[vector_ids], np.asarray(codes))
    if unique_vectors > model.config["num_prototypes"]:
        raise ValueError("Hard quantization returned more vectors than prototype entries")
    if len(vector_keys) > len(raw_keys):
        raise ValueError("Quantization cannot create more distinct inputs than the original profiles")
    result.update(original_unique_stints=int(len(raw_keys)), original_unique_profiles=int(raw_profile_count),
        distinct_quantized_vectors=int(unique_vectors),
        distinct_code_stint_combinations=result["distinct_stint_combinations"],
        code_combination_counts={key:result[key] for key in (
            "unique_stints","distinct_stint_combinations","repeated_groups","rows_in_repeated_groups",
            "maximum_group_size","per_split")},
        distinct_vector_stint_combinations=int(len(vector_keys)),
        distinct_inputs_merged=int(len(raw_keys)-len(vector_keys)),
        fraction_distinct_inputs_merged=1-len(vector_keys)/len(raw_keys),
        vector_combination_counts=vector_counts,
        labels_loaded=False, pooling_executed=False)
    # The primary requested count is equality of the actual quantized vectors,
    # while the separate ID count reveals any duplicate codebook entries.
    result.update(vector_counts)
    result.update(distinct_home_lineups=int(len(np.unique(vector_keys[:, :5], axis=0))),
        distinct_away_lineups=int(len(np.unique(vector_keys[:, 5:], axis=0))),
        distinct_lineups_either_side=int(len(np.unique(np.concatenate((vector_keys[:, :5], vector_keys[:, 5:])), axis=0))))
    return result


def audit_run(data_dir, run_dir):
    """Audit a saved VQ checkpoint against its frozen prepared input cohort."""
    from .model import QuantizedStintMLP

    directory, output = Path(data_dir).resolve(), Path(run_dir).resolve()
    checkpoint = output/"best.pt"
    before = digest(checkpoint)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    profiles, manifest, state = load_profiles(directory)
    if (saved["input_sha256"] != provenance(directory) or saved["feature_names"] != manifest["feature_names"]
            or saved["preprocessing"] != state or saved.get("checkpoint_metric") != "dev_bce"):
        raise ValueError("Frozen checkpoint and representation-audit data differ")
    network = QuantizedStintMLP(**saved["model_config"])
    network.load_state_dict(saved["state_dict"], strict=True)
    arrays = load_lineups(directory, len(profiles))
    result = audit_profiles(network, profiles, arrays)
    network.eval()
    with torch.inference_mode():
        assignments, _ = network.encode_assignments(torch.from_numpy(profiles))
    exports = {
        "profile_assignments.npy":assignments.cpu().numpy().astype(np.int64, copy=False),
        "codebook.npy":network.codebook.weight.detach().cpu().numpy(),
    }
    for name, values in exports.items():
        path = output/name
        if path.exists():
            if not np.array_equal(np.load(path, allow_pickle=False), values):
                raise ValueError(f"Frozen representation export changed: {name}")
        else:
            np.save(path, values, allow_pickle=False)
    if digest(checkpoint) != before:
        raise ValueError("Representation audit modified the frozen checkpoint")
    result.update(checkpoint=str(checkpoint), checkpoint_sha256=before, best_epoch=saved["epoch"],
        input_sha256=provenance(directory, include_test=True),
        profile_assignment_source="profile_assignments.npy uses the prepared profiles.npy row indices",
        representation_exports={name:dict(path=str(output/name),sha256=digest(output/name),shape=list(values.shape))
                                for name, values in exports.items()})
    return result
