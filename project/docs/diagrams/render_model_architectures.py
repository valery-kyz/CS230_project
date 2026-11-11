"""Render both MLP architecture diagrams, including pooling and scorer formulas.

Run with the project's Matplotlib dependency installed:
    python project/docs/diagrams/render_model_architectures.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs230-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "cs230-render-cache"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


PROJECT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 1600, 1510
INK, MUTED, LINE = "#20252b", "#5c6470", "#c9ced5"


def draw(kind):
    config = json.loads((PROJECT / "models" / kind / "config.json").read_text())
    feature_count = len(json.loads((PROJECT / "data/feature_plan.json").read_text())["feature_names"])
    encoder_hidden = config["model_config"]["encoder_hidden_dim"]
    embedding = config["model_config"]["embedding_dim"]
    first, second = config["model_config"]["head_hidden_dims"]
    dropout = config["model_config"]["dropout"]
    stint = kind == "stints"
    context_width = 2 if stint else 0
    scorer_width = 4 * embedding + context_width
    widths = (feature_count, encoder_hidden, embedding)
    scorer_widths = (scorer_width, first, second, 1)
    parameters = 1 + sum(a * b + b for a, b in zip(widths, widths[1:]))
    parameters += sum(a * b + b for a, b in zip(scorer_widths, scorer_widths[1:]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def text(y, value, size=13, color=INK, weight="normal", x=WIDTH / 2, ha="center"):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                       va="center", ha=ha)

    def panel(y, height, title):
        ax.add_patch(Rectangle((64, y), WIDTH - 128, height, fill=False,
                               edgecolor=LINE, linewidth=0.9))
        text(y + 27, title, 13, weight="bold", x=88, ha="left")

    def arrow(start, stop):
        ax.add_patch(FancyArrowPatch((WIDTH / 2, start + 3), (WIDTH / 2, stop - 3),
                                    arrowstyle="-|>", mutation_scale=12,
                                    linewidth=0.9, color=MUTED))

    title = "Stint MLP" if stint else "Whole-game MLP"
    text(61, title, 26, weight="bold", x=64, ha="left")
    text(108, "Architecture and formulas · Same-season final player profiles", 12.5,
         MUTED, x=64, ha="left")

    panel(150, 100, "Player inputs")
    participants = "Five players per side" if stint else "All positive-minute players on each side"
    text(216, f"{participants} · {feature_count} normalized features per player", 13.5)
    arrow(250, 280)

    panel(280, 120, "Shared player encoder")
    text(345, rf"$e_i = \phi(x_i) \in \mathbb{{R}}^{{{embedding}}}$", 19)
    text(378, f"{feature_count} → {encoder_hidden} ReLU → {embedding} ReLU · Same encoder weights for every player on both teams", 12.1, MUTED)
    arrow(400, 430)

    panel(430, 150, "Pool each team")
    if stint:
        text(501, r"$T = \frac{1}{5}\sum_{i=1}^{5} e_i$", 20)
        text(550, f"Apply separately to H and A · Each player has weight 1/5 · Team vectors have {embedding} values", 12.3, MUTED)
    else:
        text(501, r"$T = \sum_i w_i e_i,\qquad w_i = \frac{m_i}{\sum_{j\,\in\,\mathrm{same\ team}} m_j}$", 20)
        text(550, f"Apply separately to H and A · m = actual minutes played · Team vectors have {embedding} values", 12.3, MUTED)
    arrow(580, 610)

    panel(610, 170, "Matchup representation")
    context = r";c" if stint else ""
    text(679, rf"$q = [H;\ A;\ H-A;\ H\odot A{context}] \in \mathbb{{R}}^{{{scorer_width}}}$", 19)
    if stint:
        text(721, r"$c = [m_0/20,\ t_0/48]$", 17)
        text(755, "m₀ = starting home score margin · t₀ = elapsed game minutes at stint start · ⊙ = elementwise product", 11.8, MUTED)
    else:
        text(729, "H = home team vector · A = away team vector · ⊙ = elementwise product", 12.4, MUTED)
        text(757, "Concatenate the four blocks into a single scorer input.", 12, MUTED)
    arrow(780, 810)

    panel(810, 330, "Shared scorer")
    context_term = r"+W_Cc" if stint else ""
    text(881, r"$h_1 = \mathrm{ReLU}\!\left(W_HH + W_AA + W_D(H-A) + W_P(H\odot A)"
         + context_term + r"+ b_1\right)$", 18)
    blocks = f"W_H, W_A, W_D, W_P: {first} × {embedding} each"
    if stint:
        blocks += f"; W_C: {first} × 2"
    text(924, blocks + f" · Combined first-layer matrix: {first} × {scorer_width}", 12, MUTED)
    text(976, r"$s_\theta = w_3^{\top}D_p\!\left(\mathrm{ReLU}\!\left(W_2D_p(h_1)+b_2\right)\right)+b_3$", 18)
    text(1021, f"{scorer_width} → {first} ReLU → Dropout → {second} ReLU → Dropout → 1", 13)
    text(1063, "Each input block has its own weights; one complete scorer is reused for both team orderings.", 12.2, MUTED)
    text(1104, f"Dₚ = dropout with p = {dropout:g} during training; identity during evaluation.", 12, MUTED)
    arrow(1140, 1170)

    panel(1170, 230, "Combine the two scores and obtain a probability")
    if stint:
        text(1237, r"$\ell = s_\theta(H,A,c) - s_\theta(A,H,c^{\mathrm{rev}}) + v\,b_{\mathrm{home}}$", 19)
        text(1280, r"$c^{\mathrm{rev}} = [-c_1,\ c_2]$", 17)
        text(1317, "Same θ in both calls · b_home = learned venue bias · v = venue sign, default +1", 12, MUTED)
    else:
        text(1237, r"$\ell = s_\theta(H,A) - s_\theta(A,H) + v\,b_{\mathrm{home}}$", 19)
        text(1280, "Same θ in both calls · b_home = learned venue bias · v = venue sign, default +1", 12.3, MUTED)
    text(1351, r"$p_{\mathrm{home}} = \sigma(\ell)$", 18)
    outcome = "home outscores away in a non-tied stint" if stint else "home wins the game"
    text(1380, f"forward() returns ℓ; sigmoid gives P({outcome}).", 12, MUTED)

    text(1443, f"{parameters:,} parameters · Training: BCE on logits · Mini-batch: {config['batch_size']} {'stints' if stint else 'games'}", 12, MUTED, x=64, ha="left")
    text(1480, f"Source: models/{kind}/network.py · H = pooled home team vector; A = pooled away team vector.", 11.1, MUTED, x=64, ha="left")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for label in ax.texts:
        bounds = label.get_window_extent(renderer)
        if (bounds.x0 < 63 or bounds.x1 > fig.bbox.width - 63
                or bounds.y0 < 0 or bounds.y1 > fig.bbox.height):
            raise ValueError(f"Text outside diagram margins: {label.get_text()}")
        for other, previous in labels:
            if bounds.overlaps(previous):
                raise ValueError(f"Overlapping labels: {label.get_text()} / {other.get_text()}")
        labels.append((label, bounds))

    base = PROJECT / "models" / kind / "diagram"
    fig.savefig(base.with_suffix(".svg"), metadata={"Title": title, "Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=180, metadata={"Title": title})
    plt.close(fig)
    print(f"Rendered {kind}: {parameters:,} parameters, scorer {scorer_width} → {first} → {second} → 1")


if __name__ == "__main__":
    for model in ("whole_game", "stints"):
        draw(model)
