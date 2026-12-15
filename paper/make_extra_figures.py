"""Figures 2 and 3 from the values reported in Section 4 and Tables 1-2: how often each mark appears in Supported
and Refuted evidence, and per-language macro-F1 for every input and model.

  python paper/make_extra_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent / "figures"
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#e3a800", "#d62728", "#5fa65a"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})


def marks():
    rows = [("ru: search-engine greeting", 94.8, 11.7), ("en: starts with [1]", 83.2, 12.7),
            ("uk: verdict word", 0.6, 77.5), ("ru: verdict word", 5.9, 29.8), ("en: verdict word", 5.2, 28.6),
            ("zh: verdict word", 3.7, 9.4)]
    fig, ax = plt.subplots(figsize=(7.0, 2.9), dpi=200)
    y = np.arange(len(rows)); h = 0.38
    ax.barh(y - h / 2, [r[1] for r in rows], h, color=GREEN, label="Supported evidence")
    ax.barh(y + h / 2, [r[2] for r in rows], h, color=RED, label="Refuted evidence")
    for i, (_, s, r) in enumerate(rows):
        ax.text(s + 1, i - h / 2, f"{s:.1f}", va="center", fontsize=7)
        ax.text(r + 1, i + h / 2, f"{r:.1f}", va="center", fontsize=7)
    ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 105)
    ax.set_xlabel("evidence texts containing the mark (%)"); ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_marks.png"); fig.savefig(OUT / "fig_marks.pdf")


def heatmap():
    rows = [("claim only (n-grams)", [0.584, 0.868, 0.950, 0.572]),
            ("evidence only (n-grams)", [0.631, 0.989, 0.995, 0.696]),
            ("claim + evidence (n-grams)", [0.631, 0.989, 0.995, 0.713]),
            ("format only, no words", [0.543, 0.944, 0.931, 0.352]),
            ("format only, artefacts removed", [0.117, 0.944, 0.493, 0.330]),
            ("evidence, artefacts removed", [0.630, 0.989, 0.971, 0.710]),
            ("XLM-R, raw", [0.643, 1.000, 0.997, 0.676]),
            ("XLM-R, removed + verdict words deleted", [0.633, 1.000, 0.993, 0.669]),
            ("multilingual-E5, raw", [0.652, 0.999, 0.999, 0.709])]
    m = np.array([r[1] for r in rows])
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE])
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if m[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), ["English", "Ukrainian*", "Russian*", "Chinese"]); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_language_heatmap.png"); fig.savefig(OUT / "fig_language_heatmap.pdf")


if __name__ == "__main__":
    marks(); heatmap(); print("wrote figures")
