# Models

[`ridge.py`](ridge.py) fits the baseline and calibrates its margin into a win
logit. [`attention.py`](attention.py)
defines the attention block with an overlap prior and padding masks.
[`coplay.py`](coplay.py) shares that backbone across both attention models.
[`coplay_mlp.py`](coplay_mlp.py) learns interaction features from teammate and opponent
pairs and pools them by shared court time for the standalone MLP baseline.
See the [co-play MLP architecture](coplay_mlp.md).
