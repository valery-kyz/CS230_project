"""Export and verify the two-standard-model ensemble on the app's seed-42 split."""

from pathlib import Path
from tempfile import TemporaryDirectory

import keras
from keras import ops
import numpy as np

from nba_lineup_demo.inference import outcome
from nba_lineup_demo.models.coplay import ATTENTION_INPUTS, _model_inputs
from ..whole_game_attention_comparison import REFERENCE, read_partition, score
from ..whole_game_teammate_pre_norm.forward import build_panel, load_panel
from .run import ARTIFACTS


def export_ensemble(member_paths, output, verification_sets):
    models = [keras.saving.load_model(path, compile=False) for path in member_paths]
    inputs = _model_inputs(verification_sets[0]["home"].shape[1])
    logits = []
    for name, model in zip(("standalone_first", "standalone_second"), models, strict=True):
        member = keras.Model(model.input, model.output["logit"], name=name)
        logits.append(ops.cast(member(inputs, training=False), "float64"))

    # Odds of the mean probability are the sum of home probabilities divided by the sum of away probabilities.
    x, y = logits
    home = ops.logaddexp(-ops.softplus(-x), -ops.softplus(-y))
    away = ops.logaddexp(-ops.softplus(x), -ops.softplus(y))
    ensemble = keras.Model(inputs, {"logit": home - away}, name="two_standard_attention")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        path = Path(temporary) / "model.keras"
        ensemble.save(path)
        saved = keras.saving.load_model(path, compile=False)
        for data in verification_sets:
            probs = [outcome(score(member, data, ATTENTION_INPUTS))[1] for member in models]
            result = outcome(score(saved, data, ATTENTION_INPUTS))[1]
            np.testing.assert_allclose(result, np.mean(probs, axis=0), rtol=0, atol=1e-7)
            np.testing.assert_array_equal(result > .5, np.mean(probs, axis=0) > .5)
        path.replace(output / "model.keras")


def main():
    reference = REFERENCE / "seed_42"
    experiment = ARTIFACTS / "standalone"
    test = read_partition(reference / "data", "test", ATTENTION_INPUTS)
    later, _ = build_panel(reference / "data", *load_panel())
    export_ensemble((reference / "run/coplay_attention/model.keras",
                     experiment / "variant_0/seed_42/model.keras"),
                    experiment / "two_standard/seed_42", (test, later))


if __name__ == "__main__":
    main()
