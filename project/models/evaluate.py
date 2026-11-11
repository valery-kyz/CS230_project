"""Evaluate a saved checkpoint on an explicitly selected partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .train import ROOT, check_split_games, digest, load_model, load_split, metrics, predict_logits, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, help="Optional metrics JSON; otherwise print only")
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    kind = saved["model"]
    directory = args.data_dir or ROOT/"data/processed"/kind
    manifest = read(directory/"feature_manifest.json")
    preprocessing = read(directory/"preprocessing.json")
    if saved["feature_names"] != manifest["feature_names"] or saved["preprocessing"] != preprocessing:
        raise ValueError("Checkpoint feature order/preprocessing differs from the evaluation dataset")
    check_split_games(directory, ("train", "dev", "test") if args.split == "test" else ("train", "dev"))
    data = load_split(directory, args.split, kind)
    model = load_model(saved)
    logits = predict_logits(model, data, kind, args.batch_size)
    prior = saved["train_prior"]
    result = dict(model=kind, split=args.split, checkpoint_epoch=saved["epoch"],
                  data_sha256=digest(directory/f"{args.split}.npz"),
                  metrics=metrics(logits, data["target"]),
                  constant_baseline=metrics(np.full(len(logits), np.log(prior/(1-prior))), data["target"]))
    if args.output:
        if args.output.exists():
            raise ValueError("Use a new evaluation output file")
        write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
