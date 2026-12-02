"""Replay the final report's saved Ridge and five-fit attention models."""

import argparse
import csv
import json
from pathlib import Path

import keras
import numpy as np

from .models.coplay import ATTENTION_INPUTS  # Also registers custom Keras layers.
from .models.ridge import CORE_INPUTS


def read_inputs(path, shapes, *, labels=False):
    """Read one game or a held-out partition of normalized model inputs."""
    with np.load(path, allow_pickle=False) as saved:
        inputs = {name: np.asarray(saved[name], dtype=np.float32) for name in shapes}
        if labels:
            margins = np.asarray(saved["margin"])
            wins = np.asarray(saved["home_win"])
    for name, array in inputs.items():
        expected = tuple(shapes[name])
        if labels:
            expected = (len(margins), *expected)
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"{path}: {name} must have finite values and shape {expected}")
    if not labels:
        return {name: array[None, ...] for name, array in inputs.items()}
    if (margins.shape != wins.shape or margins.ndim != 1 or not len(margins)
            or not np.isfinite(margins).all() or np.any(margins == 0)
            or not np.array_equal(wins, margins > 0)):
        raise ValueError(f"{path}: invalid game margins or winner labels")
    return inputs, margins, wins


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def ensemble_logit(member_logits):
    """Logit of the mean member probability, calculated without rounding."""
    log_home = -np.logaddexp(0.0, -member_logits)
    log_away = -np.logaddexp(0.0, member_logits)
    return np.logaddexp.reduce(log_home, axis=0) - np.logaddexp.reduce(log_away, axis=0)


class FoldModels:
    def __init__(self, bundle, fold, shapes):
        self.shapes = shapes
        self.ridge = keras.saving.load_model(bundle / fold["ridge"], compile=False, safe_mode=True)
        if len(fold["members"]) != 5:
            raise ValueError("Each report ensemble must contain five fits")
        self.members = [keras.saving.load_model(bundle / path, compile=False, safe_mode=True)
                        for path in fold["members"]]
        for model, names in ((self.ridge, CORE_INPUTS), *[(member, ATTENTION_INPUTS)
                                                             for member in self.members]):
            actual = {tensor.name: tuple(tensor.shape[1:]) for tensor in model.inputs}
            if actual != {name: tuple(shapes[name]) for name in names}:
                raise ValueError(f"Unexpected input schema in {model.name}")

    def score(self, inputs):
        ridge_output = self.ridge({name: inputs[name] for name in CORE_INPUTS}, training=False)
        margin = np.asarray(ridge_output["margin"]).reshape(-1)
        base = np.asarray(ridge_output["logit"]).reshape(-1)
        members = []
        for model in self.members:
            output = model(inputs, training=False)
            member_base = np.asarray(output["base_logit"]).reshape(-1)
            if not np.allclose(member_base, base, rtol=0, atol=1e-8):
                raise ValueError("The attention fit and Ridge baseline do not match")
            members.append(np.asarray(output["total_logit"]).reshape(-1))
        logits = np.stack(members)
        return {"ridge_logit": base, "ridge_margin": margin,
                "member_logits": logits, "ensemble_logit": ensemble_logit(logits)}


def metric_row(test, validation, margins):
    """Match the report's strict, near, and log-loss calculations."""
    actual = margins
    truth = actual > 0
    results = {}
    for name, score_key, probability_key in (("ridge", "ridge_margin", "ridge_logit"),
                                             ("ensemble", "ensemble_logit", "ensemble_logit")):
        score = test[score_key]
        reference = validation[score_key]
        validation_margins = validation["actual_margin"]
        scale = float(np.dot(reference, validation_margins) / np.dot(reference, reference))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a positive validation-fitted margin scale")
        logits = test[probability_key]
        correct = (logits > 0) == truth
        near = correct | (np.abs(scale * score - actual) <= 5)
        losses = np.logaddexp(0.0, np.where(truth, -logits, logits))
        results[name] = {"correct": int(correct.sum()), "near_correct": int(near.sum()),
                         "strict_accuracy": float(correct.mean()), "near_accuracy": float(near.mean()),
                         "log_loss": float(losses.mean())}
    return {"games": len(actual), **results}


def evaluate(bundle, manifest):
    shapes = manifest["input_shapes"]
    late, next_openings = {}, {}
    january_opening = None
    for season, fold in manifest["folds"].items():
        models = FoldModels(bundle, fold, shapes)
        val_inputs, val_margins, _ = read_inputs(bundle / fold["validation"], shapes, labels=True)
        validation = {**models.score(val_inputs), "actual_margin": val_margins}
        for field in ("same_season", "next_season"):
            if field not in fold:
                continue
            inputs, margins, _ = read_inputs(bundle / fold[field], shapes, labels=True)
            result = metric_row(models.score(inputs), validation, margins)
            if field == "same_season":
                late[season] = result
            elif "same_season" in fold:
                next_openings[fold["next_label"]] = {"checkpoint_season": season, **result}
            else:
                january_opening = {"season": fold["next_label"], **result}
    if len(late) != 3 or len(next_openings) != 3 or january_opening is None:
        raise ValueError("Expected three late-season and next-season folds, plus one January opening fold")
    late_mean = {"games": sum(row["games"] for row in late.values())}
    for model in ("ridge", "ensemble"):
        late_mean[model] = {key: float(np.mean([row[model][key] for row in late.values()]))
                            for key in ("strict_accuracy", "near_accuracy", "log_loss")}
    return {"late_season_mean": late_mean, "late_season_by_fold": late,
            "january_opening": january_opening, "next_season_openings": next_openings}


def predict(bundle, manifest, fold_name, path):
    models = FoldModels(bundle, manifest["folds"][fold_name], manifest["input_shapes"])
    inputs = read_inputs(path, manifest["input_shapes"])
    scores = models.score(inputs)
    probability = float(sigmoid(scores["ensemble_logit"])[0])
    return {"fold": fold_name, "ridge_home_win_probability": float(sigmoid(scores["ridge_logit"])[0]),
            "fit_home_win_probabilities": sigmoid(scores["member_logits"][:, 0]).tolist(),
            "ensemble_home_win_probability": probability,
            "predicted_winner": "home" if probability > 0.5 else "away"}


def example_for_game(bundle, manifest, game_id):
    with (bundle / manifest["answers"]).open(newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["game_id"] == game_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one prepared example for game ID {game_id}; found {len(matches)}")
    row = matches[0]
    return bundle / manifest["examples"] / row["file"], {
        key: row[key] for key in ("game_id", "date", "matchup")
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, default=Path("reproduction"),
                             help="Model bundle directory (default: reproduction)")
        if name == "predict":
            command.add_argument("--fold", help="Checkpoint fold (defaults to the examples fold)")
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--input", type=Path, help="One prepared feature-vector file")
            source.add_argument("--game-id", help="Look up one of the 100 prepared examples")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads((args.bundle / "manifest.json").read_text())
        if args.command == "predict":
            fold = args.fold or manifest["examples_fold"]
            path, description = args.input, {}
            if args.game_id is not None:
                if fold != manifest["examples_fold"]:
                    raise ValueError("Prepared examples must use their original checkpoint fold")
                path, description = example_for_game(args.bundle, manifest, args.game_id)
            result = {**description, **predict(args.bundle, manifest, fold, path)}
        else:
            result = evaluate(args.bundle, manifest)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (csv.Error, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
