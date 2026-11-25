"""Rerun the reported 120-feature models on verified season-end profiles."""

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.stints_unfiltered_bce import train as base
from . import train
from .model import model_class


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs/same_season_final"
REFERENCE = HERE / "outputs/feature_comparison"
SELECTION = HERE / "selection/feature_sets.json"
SEEDS = (42, 43, 44)
CANDIDATES = ("linear_l2_1e-01", "nonlinear_additive", "interaction_mlp")
TIMING = "same_season_final"


def matched_config(root, spec):
    reference = base.read_json(REFERENCE / "matrix.json")
    config = train.configuration(reference["config"])
    selection = base.read_json(REFERENCE / "dev_selection.json")
    linear = selection["policies"]["chronological_game"]["linear_penalty_by_count"]["120"]
    if (reference["selection_manifest_sha256"] != spec["sha256"]
            or reference["seeds"] != list(SEEDS) or linear["candidate"] != CANDIDATES[0]):
        raise ValueError("The reference feature list, seeds or selected linear penalty changed")
    for code in (HERE / "train.py", HERE / "model.py", Path(base.__file__), base.ROOT / "network.py"):
        if base.digest(code) != reference["code_sha256"][str(code)]:
            raise ValueError(f"The original model or trainer changed: {code}")
    for seed in SEEDS:
        for split in ("train", "dev", "test"):
            name = f"seed_{seed}/{split}.npz"
            original = Path(reference["data_dir"]) / "chronological_game" / name
            if base.digest(root / "data" / name) != reference["data_sha256"][str(original)]:
                raise ValueError(f"The original chronological partition changed: {name}")
        for candidate in CANDIDATES:
            old = REFERENCE / "chronological_game/features_120" / candidate / f"seed_{seed}/config.json"
            settings = base.read_json(old)
            if settings["suite_config"] != config or settings["torch_version"] != str(torch.__version__):
                raise ValueError(f"Training settings or PyTorch version differ from {old}")
    return config


def load_data(directory, spec, splits):
    values, manifest, state = base.load_profiles(directory)
    if (manifest["feature_names"] != spec["document"]["original_feature_names"]
            or manifest["feature_timing"] != TIMING
            or manifest["profile_phase"] != "Regular Season"
            or manifest["profile_season_offset"] != 0
            or manifest["intended_use"] != "retrospective_analysis"):
        raise ValueError(f"Require season-end regular-season profiles in the original feature order: {directory}")
    names, indices = spec["feature_names"], spec["indices"]
    partitions = {split: base.load_partition(directory, split, len(values)) for split in splits}
    base.ensure_disjoint(*partitions.values())
    return dict(
        directory=directory, profiles=torch.from_numpy(np.ascontiguousarray(values[:, indices])),
        manifest=dict(manifest, feature_count=len(names), feature_names=names),
        preprocessing=train.subset_preprocessing(state, names, indices), partitions=partitions,
        tensors={name: base.tensor_partition(partition) for name, partition in partitions.items()},
        input_sha256=base.provenance(directory), spec=spec,
    )


def fit_seed(root, spec, config, seed):
    directory = root / "data" / f"seed_{seed}"
    cache = load_data(directory, spec, ("train", "dev"))
    for candidate in CANDIDATES:
        output = root / candidate / f"seed_{seed}"
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            print(f"Fitting {candidate}, seed {seed}", flush=True)
            with TemporaryDirectory(prefix=".fit-", dir=output.parent) as tmp:
                staged = Path(tmp) / "run"
                if candidate in train.LINEAR:
                    train.fit_linear(cache, staged, candidate, config, seed)
                else:
                    train.fit_neural(cache, staged, candidate, config, seed)
                # The legacy trainers stamp their original timing. Publish the fit with its actual input timing.
                record = base.read_json(staged / "config.json")
                record.update({key: cache["manifest"][key] for key in (
                    "feature_timing", "profile_phase", "profile_season_offset", "intended_use"
                )})
                base.write_json(staged / "config.json", record)
                train.check_completed(directory, staged, spec, candidate, config, seed)
                staged.rename(output)
        train.check_completed(directory, output, spec, candidate, config, seed)
        if base.read_json(output / "config.json")["feature_timing"] != TIMING:
            raise ValueError(f"Existing checkpoint has different feature timing: {output}")


def evaluate(root, spec, config, frozen):
    torch.set_num_threads(config["threads"])
    for seed in SEEDS:
        cache = load_data(root / "data" / f"seed_{seed}", spec, ("test",))
        target = cache["partitions"]["test"]["target"]
        for candidate in CANDIDATES:
            output = root / candidate / f"seed_{seed}"
            checkpoint = output / "best.pt"
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            record = base.read_json(output / "config.json")
            if (base.digest(checkpoint) != frozen[str(checkpoint.relative_to(root))]
                    or base.digest(output / "config.json") != frozen[str((output / "config.json").relative_to(root))]
                    or saved["input_sha256"] != cache["input_sha256"]
                    or saved["feature_names"] != spec["feature_names"]):
                raise ValueError(f"Checkpoint, configuration or profile inputs changed: {output}")
            model = model_class(record["model_family"])(**saved["model_config"])
            profiles = cache["profiles"]
            if candidate in train.LINEAR:
                model, profiles = model.double(), profiles.double()
            model.load_state_dict(saved["state_dict"])
            model.eval()
            logits = base.predict_logits(model, profiles, cache["tensors"]["test"], config["batch_size"])
            prior = saved["train_prior"]
            test = dict(model=base.metrics(logits, target), checkpoint_epoch=saved["epoch"],
                        constant_baseline=base.metrics(np.full(len(target), math.log(prior / (1 - prior))), target))
            np.savez_compressed(output / "test_predictions.npz", logits=logits, target=target,
                                row_indices=cache["partitions"]["test"]["row_indices"])
            metrics = base.read_json(output / "metrics.json")
            base.write_json(output / "metrics.json", dict(metrics, test=test, test_evaluated=True))
            print(f"Test {candidate}, seed {seed}: BCE {test['model']['bce']:.6f}", flush=True)


def run(root=OUTPUT):
    root = Path(root).resolve()
    spec = train.feature_spec(SELECTION, 120)
    config = matched_config(root, spec)
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as workers:
        jobs = [workers.submit(fit_seed, root, spec, config, seed) for seed in SEEDS]
        for job in jobs:
            job.result()

    frozen_paths = [root / candidate / f"seed_{seed}" / name
                    for candidate in CANDIDATES for seed in SEEDS for name in ("best.pt", "config.json")]
    frozen = {str(path.relative_to(root)): base.digest(path) for path in frozen_paths}
    for seed in SEEDS:
        name = f"data/seed_{seed}/test.npz"
        frozen[name] = base.digest(root / name)
    freeze_path = root / "frozen_models.json"
    if freeze_path.exists() and base.read_json(freeze_path) != frozen:
        raise ValueError("A frozen checkpoint or test partition changed")
    base.write_json(freeze_path, frozen)
    evaluate(root, spec, config, frozen)


if __name__ == "__main__":
    run()
