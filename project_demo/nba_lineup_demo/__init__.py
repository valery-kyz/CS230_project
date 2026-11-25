"""Whole-game NBA lineup models and their data workflow."""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

MODEL_IDS = ("ridge", "coplay_attention", "ridge_coplay_attention")
