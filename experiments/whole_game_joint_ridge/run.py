"""Jointly update the linear win score and the whole-game co-play model."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.whole_game_identity_ablation import run as identity
from experiments.whole_game_identity_ablation.model import IdentityCorrection
from experiments.whole_game_shuffled import run as shared
from experiments.whole_game_training_seasons import ridge_residual as ridge
from model.common import file_hash, write_json
from whole_game.models.train import roster_difference


ROOT = Path(__file__).resolve().parent
REFERENCES = {
    "chronological": ROOT.parent / "whole_game_identity_ablation" / "outputs" / "chronological",
    "shuffled": ROOT.parent / "whole_game_identity_ablation" / "outputs" / "shuffled_player_8d",
}
PENALTIES = {"joint_ridge": 0., "joint_ridge_anchored": .1}


class GameSplit(NamedTuple):
    features: tuple[torch.Tensor, ...]
    linear_design: torch.Tensor
    offset: np.ndarray
    margin: np.ndarray
    game_ids: np.ndarray
    source_indices: np.ndarray


class JointRidge(nn.Module):
    """Add a shared linear coefficient update to each game's original ridge score."""

    def __init__(self, attention_config):
        super().__init__()
        self.attention = IdentityCorrection(**attention_config).model
        count = attention_config["model_config"]["model_config"]["feature_count"]
        # The attention module already learns the home intercept.
        self.linear_delta = nn.Parameter(torch.zeros(count))

    def forward(self, design, *attention_inputs):
        correction, _ = self.attention(*attention_inputs)
        return correction, design @ self.linear_delta


def prepare(data, offset, design):
    features = tuple(torch.from_numpy(value) for value in shared.win_api.inputs(data, "attention"))
    return GameSplit(features, torch.from_numpy(design.astype(np.float32)), offset, data.score,
                     data.audit.game_id.astype(str).to_numpy(dtype=str), data.source_indices)


@torch.inference_mode()
def predict(model, data, batch_size):
    correction, update = [], []
    model.eval()
    for start in range(0, len(data.margin), batch_size):
        rows = slice(start, start + batch_size)
        attention, linear = model(data.linear_design[rows], *(value[rows] for value in data.features))
        correction.append(attention)
        update.append(linear)
    attention, linear = torch.cat(correction).numpy(), torch.cat(update).numpy()
    scores = data.offset + (attention + linear)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite joint win prediction")
    return scores, linear


def fit_variant(protocol, seed, name, train, dev, attention_config, settings, reference_ridge, output):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = JointRidge(attention_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    offset = torch.from_numpy(train.offset.astype(np.float32))
    outcomes = torch.from_numpy((train.margin > 0).astype(np.float32))
    penalty = PENALTIES[name]
    log_loss = identity.log_loss
    best_scores, linear = predict(model, dev, settings.batch_size)
    np.testing.assert_array_equal(best_scores, dev.offset)
    best = significant = log_loss(best_scores, dev.margin)
    best_epoch = stale = 0
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [dict(epoch=0, train_log_loss=log_loss(train.offset, train.margin), dev_log_loss=best)]
    started = monotonic()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        total_loss = 0.
        for rows in torch.randperm(len(train.margin), generator=generator).split(settings.batch_size):
            optimizer.zero_grad(set_to_none=True)
            attention, linear = model(train.linear_design[rows], *(value[rows] for value in train.features))
            loss = F.binary_cross_entropy_with_logits(offset[rows] + (attention + linear), outcomes[rows])
            (loss + penalty * linear.square().mean()).backward()
            optimizer.step()
            total_loss += loss.item() * len(rows)
        scores, linear = predict(model, dev, settings.batch_size)
        loss = log_loss(scores, dev.margin)
        history.append(dict(epoch=epoch, train_log_loss=total_loss / len(train.margin), dev_log_loss=loss))
        if loss < best:
            best, best_epoch, best_scores = loss, epoch, scores
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if loss < significant - settings.min_delta:
            significant, stale = loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= settings.patience:
            print(f"{protocol} seed {seed} {name} epoch {epoch:02d} dev {loss:.5f}, "
                  f"best {best:.5f} at {best_epoch} ({monotonic() - started:.0f}s)", flush=True)
        if stale >= settings.patience:
            break

    model.load_state_dict(state)
    _, linear = predict(model, dev, settings.batch_size)
    diagnostics = dict(dev_mean_abs_linear_logit_update=float(np.abs(linear).mean()),
                       dev_log_loss_change_without_linear_update=log_loss(best_scores - linear, dev.margin) - best)
    fit = dict(best_epoch=best_epoch, history=history, diagnostics=diagnostics, anchor_weight=penalty,
               parameter_count=sum(value.numel() for value in model.parameters()))
    # Inference uses one effective linear coefficient vector and the parallel attention score.
    coefficient, intercept, scale = reference_ridge
    torch.save(dict(attention_config=attention_config, state_dict=state, epoch=best_epoch,
                    linear_coefficient=torch.from_numpy(scale * coefficient) + state["linear_delta"].double(),
                    linear_intercept=float(scale * intercept)), output / f"{name}.pt")
    write_json(output / f"{name}_fit.json", fit)
    return fit


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = JointRidge(checkpoint["attention_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model


def save_predictions(output, reference, name, data, settings):
    with np.load(reference / f"{name}_predictions.npz", allow_pickle=False) as saved:
        for key, actual in (("game_ids", data.game_ids), ("target_margin", data.margin),
                            ("source_indices", data.source_indices)):
            np.testing.assert_array_equal(saved[key], actual)
        np.testing.assert_allclose(saved["ridge"], data.offset, atol=1e-9, rtol=1e-10)
        baseline = saved["baseline"].astype(float)
    old_model = identity.restore(reference / "baseline.pt").model
    replay, _ = shared.win_api.infer(old_model, [value.numpy() for value in data.features],
                                    batch_size=settings.batch_size)
    np.testing.assert_allclose(data.offset + replay, baseline, atol=2e-6, rtol=2e-6)
    reconstructed = {}
    for arm in PENALTIES:
        scores, linear = predict(load_model(output / f"{arm}.pt"), data, settings.batch_size)
        reconstructed[arm] = scores
        reconstructed[f"{arm}_linear_update"] = linear
    np.savez_compressed(output / f"{name}_predictions.npz", game_ids=data.game_ids,
                        source_indices=data.source_indices, target_margin=data.margin,
                        ridge=data.offset, baseline=baseline, **reconstructed)


def ridge_reference(reference):
    with np.load(reference / "ridge_offset.npz", allow_pickle=False) as saved:
        return (saved["coefficient"], saved["intercept"], float(saved["logit_scale"])), saved["fold_ids"]


def fit_seed(protocol, seed, settings, output):
    shared.configure_runtime("cpu", seed, settings.threads)
    reference = REFERENCES[protocol] / f"seed_{seed}"
    data_dir, ridge_dir = identity.sources(protocol, seed)
    train, dev = (shared.load_split(data_dir, name) for name in ("train", "dev"))
    shared.disjoint(dict(train=train, dev=dev))
    reference_ridge, saved_folds = ridge_reference(reference)
    coef, intercept, scale = reference_ridge
    design = roster_difference(train)
    out_of_fold, folds = ridge.crossfit_ridge(design, train.score, seed)
    np.testing.assert_array_equal(folds, saved_folds)
    np.testing.assert_allclose(ridge.win_scale(out_of_fold, train.score > 0), scale, atol=1e-12)
    train = prepare(train, scale * out_of_fold, design)
    dev = prepare(dev, scale * ridge.frozen_ridge(ridge_dir, dev, "dev", coef, intercept),
                  roster_difference(dev))
    config = torch.load(reference / "baseline.pt", map_location="cpu", weights_only=True)["config"]
    baseline = shared.read(reference / "fit.json")
    output.mkdir(parents=True, exist_ok=True)
    variants = {"baseline": baseline["variants"]["baseline"]}
    for arm in PENALTIES:
        metadata = output / f"{arm}_fit.json"
        if metadata.is_file() and (output / f"{arm}.pt").is_file():
            variants[arm] = shared.read(metadata)
        else:
            variants[arm] = fit_variant(protocol, seed, arm, train, dev, config, settings, reference_ridge, output)
    save_predictions(output, reference, "dev", dev, settings)
    write_json(output / "fit.json", dict(protocol=protocol, seed=seed, variants=variants,
               baseline_checkpoint=str(reference / "baseline.pt"), counts=baseline["counts"],
               test_used_during_training=False))


def evaluate_seed(protocol, seed, settings, output):
    reference = REFERENCES[protocol] / f"seed_{seed}"
    data_dir, ridge_dir = identity.sources(protocol, seed)
    test = shared.load_split(data_dir, "test")
    for name in ("train", "dev"):
        ids = pd.read_parquet(data_dir / f"{name}_audit.parquet", columns=["game_id"]).game_id
        if set(test.audit.game_id).intersection(ids):
            raise ValueError("Test games overlap with training or validation")
    (coef, intercept, scale), _ = ridge_reference(reference)
    offset = scale * ridge.frozen_ridge(ridge_dir, test, "test", coef, intercept)
    save_predictions(output, reference, "test", prepare(test, offset, roster_difference(test)), settings)


def run(output, workers):
    reference_paths = []
    settings_by_protocol = {}
    for protocol, reference in REFERENCES.items():
        shared.check_frozen(reference)
        manifest = shared.read(reference / "experiment.json")
        if tuple(manifest["seeds"]) != identity.SEEDS or manifest["protocol"] != protocol:
            raise ValueError("Unexpected seed or split in the frozen ridge comparison")
        settings_by_protocol[protocol] = identity.Settings(**manifest["settings"])
        reference_paths.extend((reference / "experiment.json", reference / "frozen_models.json"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "experiment.json"
    specification = dict(anchors=PENALTIES, seeds=list(identity.SEEDS),
                         sha256={str(path): file_hash(path) for path in (Path(__file__), *reference_paths)})
    if manifest.exists() and shared.read(manifest) != specification:
        raise ValueError("Resume requires identical code and frozen references")
    write_json(manifest, specification)

    jobs = [(protocol, seed, output / protocol / f"seed_{seed}")
            for protocol in REFERENCES for seed in identity.SEEDS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit_seed, protocol, seed, settings_by_protocol[protocol], folder)
                 for protocol, seed, folder in jobs]
        for task in tasks:
            task.result()

    freeze = output / "frozen_models.json"
    if not freeze.exists():
        files = ("fit.json", "dev_predictions.npz", *(f"{arm}.pt" for arm in PENALTIES))
        write_json(freeze, dict(files_sha256={str(folder / name): file_hash(folder / name)
                                             for _, _, folder in jobs for name in files}))
    shared.check_frozen(output)
    for protocol, seed, folder in jobs:
        settings = settings_by_protocol[protocol]
        torch.set_num_threads(settings.threads)
        evaluate_seed(protocol, seed, settings, folder)
    shared.check_frozen(output)
    from experiments.whole_game_identity_ablation.report import write_report
    for protocol in REFERENCES:
        write_report(output / protocol, identity.SEEDS, ("baseline", *PENALTIES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "matched")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
