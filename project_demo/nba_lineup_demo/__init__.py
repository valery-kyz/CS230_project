"""Whole-game NBA lineup models and their data workflow."""

import os
import sys

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

TF_INTRA_OP_THREADS = 4

# A caller can build a model before invoking train() or load_bundle().
# Set the default before TensorFlow creates its process-wide CPU pool.
if "tensorflow" not in sys.modules:
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(TF_INTRA_OP_THREADS))

MODEL_IDS = ("ridge", "coplay_attention", "ridge_coplay_attention")


def configure_demo_threads():
    """Use four CPU threads per TensorFlow operation before creating tensors."""
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(TF_INTRA_OP_THREADS)
    except RuntimeError as error:
        # A live pool configured through the environment reports 0 via the API.
        if (tf.config.threading.get_intra_op_parallelism_threads() == 0
                and os.environ.get("TF_NUM_INTRAOP_THREADS") == str(TF_INTRA_OP_THREADS)):
            return TF_INTRA_OP_THREADS
        raise RuntimeError(
            "The demo needs four TensorFlow intra-op threads. Start a fresh process "
            "or call configure_demo_threads() before creating TensorFlow tensors."
        ) from error

    return tf.config.threading.get_intra_op_parallelism_threads()
