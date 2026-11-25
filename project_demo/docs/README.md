# Architecture diagrams

Each PDF shows the model inputs, tensor shapes, and how the score is computed.

| Model | PDF | LaTeX source |
| --- | --- | --- |
| Ridge | [Diagram](ridge.pdf) | [Source](ridge.tex) |
| Co-play attention | [Diagram](coplay_attention.pdf) | [Source](coplay_attention.tex) |
| Ridge plus co-play attention | [Diagram](ridge_coplay_attention.pdf) | [Source](ridge_coplay_attention.tex) |

From this directory, build the PDFs with a LaTeX installation that includes
TikZ and `latexmk`.

```bash
latexmk -pdf ridge.tex coplay_attention.tex ridge_coplay_attention.tex
```
