# Models

| Model ID | What it computes |
| --- | --- |
| `ridge` | A point margin from the difference between minute-weighted team profiles. |
| `coplay_attention` | A win logit using teammate and opponent lineup overlap. |
| `ridge_coplay_attention` | A learned co-play logit correction added to frozen ridge. |

[`ridge.py`](ridge.py) fits the baseline and calibrates its margin into a win
logit using out-of-fold training predictions. [`attention.py`](attention.py)
defines the attention block with an overlap prior and padding masks.
[`coplay.py`](coplay.py) shares that backbone across both attention models.

The co-play flow is projection → teammate attention → opponent attention →
minute-weighted pooling → scorer. See the [architecture diagrams](../../docs/README.md)
for tensor shapes and worked examples.
