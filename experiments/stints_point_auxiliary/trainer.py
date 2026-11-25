"""BCE plus selected full Poisson count likelihoods, with equal stint weighting."""
import math

import keras
import tensorflow as tf

from experiments.stints_outcome_labels.targets import make_targets, per_example_bce


MODES = ("baseline", "home", "away", "combined")


def poisson_nll(points, means):
    actual, mean = tf.cast(points, tf.float32), tf.cast(means, tf.float32)
    tf.debugging.assert_equal(tf.shape(actual), tf.shape(mean), "Point arrays must align")
    tf.debugging.assert_all_finite(actual, "Nonfinite count targets")
    tf.debugging.assert_all_finite(mean, "Nonfinite predicted means")
    tf.debugging.assert_greater_equal(actual, 0.)
    tf.debugging.assert_equal(actual, tf.floor(actual), "Targets must be integer counts")
    tf.debugging.assert_positive(mean)
    # Float64 arithmetic retains the normalizing constant without cancellation
    # at larger counts. Gradients flow through the cast to predicted means.
    count, mu = tf.cast(actual, tf.float64), tf.cast(mean, tf.float64)
    return tf.cast(mu - tf.math.xlogy(count, mu) + tf.math.lgamma(count + 1.), tf.float32)


def auxiliary_terms(points, means, mode):
    if mode not in MODES:
        raise ValueError("Unknown auxiliary target")
    terms = poisson_nll(points, means)
    home, away = terms[:, 0], terms[:, 1]
    auxiliary = {"baseline": tf.zeros_like(home), "home": home, "away": away,
                 "combined": (home + away) / 2.}[mode]
    return home, away, auxiliary


def make_dataset(split, batch_size):
    labels = dict(outcome=make_targets(split.target, split.features["minutes"], "outcome"),
                  points=split.target)

    def batches():
        for start in range(0, len(split), batch_size):
            yield ({key: value[start:start+batch_size] for key, value in split.features.items()},
                   {key: value[start:start+batch_size] for key, value in labels.items()})

    signature = ({key: tf.TensorSpec((None, *value.shape[1:]), tf.as_dtype(value.dtype))
                  for key, value in split.features.items()},
                 dict(outcome=tf.TensorSpec((None, 1), tf.float32), points=tf.TensorSpec((None, 2), tf.float32)))
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(split)/batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


class PointTrainer(keras.Model):
    def __init__(self, network, mode, alpha, **kwargs):
        super().__init__(**kwargs)
        if mode not in MODES or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Invalid auxiliary objective")
        if (mode == "baseline") != (alpha == 0):
            raise ValueError("Only the BCE baseline has zero auxiliary weight")
        self.network, self.mode, self.alpha = network, mode, alpha
        self.trackers = {name: keras.metrics.Mean(name=name) for name in (
            "loss", "outcome_bce", "home_nll", "away_nll", "auxiliary_nll",
            "regularization", "score_mse", "non_tie_accuracy")}

    @property
    def metrics(self):
        return list(self.trackers.values())

    def call(self, features, training=False):
        return self.network(features, training=training)

    def _terms(self, targets, prediction):
        points = targets["points"]
        outcome = tf.reshape(tf.cast(targets["outcome"], tf.float32), [-1])
        expected = tf.where(points[:, 0] > points[:, 1], 1., tf.where(points[:, 0] == points[:, 1], .5, 0.))
        tf.debugging.assert_equal(outcome, expected, "Outcome labels disagree with count targets")
        bce = per_example_bce(targets["outcome"], prediction["outcome"])
        home, away, auxiliary = auxiliary_terms(points, prediction["points"], self.mode)
        regularization = tf.add_n(self.network.losses) if self.network.losses else tf.constant(0., tf.float32)
        total = bce + self.alpha * auxiliary + regularization
        tf.debugging.assert_all_finite(total, "Nonfinite combined objective")
        score = tf.reshape(prediction["outcome"], [-1])
        return dict(loss=total, outcome_bce=bce, home_nll=home, away_nll=away,
            auxiliary_nll=auxiliary, regularization=tf.ones_like(outcome)*regularization,
            score_mse=tf.square(score-outcome),
            non_tie_accuracy=tf.cast(tf.sign(score-.5) == tf.sign(outcome-.5), tf.float32)), outcome

    def _step(self, batch, training):
        features, targets, weights = keras.utils.unpack_x_y_sample_weight(batch)
        if weights is not None:
            raise ValueError("Use equal weights per stint")
        if training:
            with tf.GradientTape() as tape:
                prediction = self(features, training=True)
                terms, outcome = self._terms(targets, prediction)
                loss = tf.reduce_mean(terms["loss"])
            variables = self.network.trainable_variables
            gradients = tape.gradient(loss, variables)
            pairs = [(gradient, variable) for gradient, variable in zip(gradients, variables) if gradient is not None]
            for gradient, _ in pairs:
                tf.debugging.assert_all_finite(tf.convert_to_tensor(gradient), "Nonfinite gradient")
            self.optimizer.apply_gradients(pairs)
        else:
            terms, outcome = self._terms(targets, self(features, training=False))
        for name, value in terms.items():
            self.trackers[name].update_state(value,
                sample_weight=tf.cast(outcome != .5, tf.float32) if name == "non_tie_accuracy" else None)
        return {name: metric.result() for name, metric in self.trackers.items()}

    def train_step(self, batch):
        return self._step(batch, True)

    def test_step(self, batch):
        return self._step(batch, False)
