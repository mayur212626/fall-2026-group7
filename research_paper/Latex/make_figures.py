"""Figures redrawn for the paper's text width, from CSVs already in the repository (no new runs).

The report draws its figures for a wider page; at the paper's text width (372 pt, about 5.2 in)
their labels shrink below 6 pt. This script redraws them at the final size, so that every label is
printed at 8 to 9 pt:

- Fig/paper_pool_utility.pdf: the quality-measure comparison of Section 5.5 (same data and marks as
  reports/Latex_report/fig/pool_utility_measure_vs_gain.pdf), as a 2x2 grid with the legend in the
  fourth panel.

Run from the repository root:

    python research_paper/Latex/make_figures.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TABLES = Path("reports/Latex_report/tables")
OUT = Path("research_paper/Latex/Fig")
TEXT_WIDTH_IN = 372 / 72.27

# The same names, colours and marks as src/component/pool_utility.py.
SET_NAMES = {"sd_prompt": "class prompts", "sd_lora": "LoRA", "sd_img2img": "img2img"}
PAIR_COLORS = {("sd_prompt", "sd_lora"): "#2a78d6", ("sd_prompt", "sd_img2img"): "#eb6834",
               ("sd_lora", "sd_img2img"): "#1baf8a"}
MARKERS = {"pretrained": "o", "scratch": "^"}
INIT_NAMES = {"pretrained": "pretrained", "scratch": "random init."}
MEASURES = [("fid", "FID (lower is better)"), ("precision", "precision (higher is better)"),
            ("recall", "recall (higher is better)")]


def pool_utility() -> Path:
    with open(TABLES / "pool_utility_comparisons.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.6))
    panels = axes.ravel()
    for ax, (name, title) in zip(panels, MEASURES):
        for r in rows:
            a, b = r[f"{name}_a"], r[f"{name}_b"]
            if a in ("", "nan") or b in ("", "nan"):
                continue
            pair = (r["set_a"], r["set_b"])
            ax.scatter(float(b) - float(a), -float(r["gain_difference"]), s=18, color=PAIR_COLORS[pair],
                       marker=MARKERS[r["init"]], alpha=0.8, linewidths=0)
        ax.axhline(0, color="#8a8a86", linewidth=0.8)
        ax.axvline(0, color="#8a8a86", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("second $-$ first set, measure")
        ax.set_ylabel("second $-$ first set, gain (points)")
        ax.grid(True, color="#e0e0e0", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    legend_ax = panels[3]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=c, marker="s", linestyle="", markersize=7,
                      label=f"{SET_NAMES[p[1]]} vs {SET_NAMES[p[0]]}") for p, c in PAIR_COLORS.items()]
    handles += [Line2D([], [], color="#5f5e5a", marker=m, linestyle="", markersize=7, label=INIT_NAMES[i])
                for i, m in MARKERS.items()]
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "paper_pool_utility.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(pool_utility())
