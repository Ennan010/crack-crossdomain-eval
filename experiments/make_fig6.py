"""Draft of the design-space figure (Figure 6) - layout v2.

Fixed SCSegamba backbone in the middle row; three numbered callouts sit in
separate rows above/below so that nothing overlaps.

Usage: python experiments/make_fig6.py
"""

import os

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = "./figures/paper"
os.makedirs(OUT, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#eaf2fb", ec="#2b5d8a", ls="-", fs=9.0, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#10243a")


def arrow(ax, p1, p2, ls="-", color="#2b5d8a", lw=1.3):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def main():
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    y = 3.85
    h = 0.75

    # ---- backbone chain ----
    box(ax, 0.25, y, 1.05, h, "Input\n512x512", fc="#f4f4f4")
    box(ax, 1.65, y, 1.25, h, "Patch\nEmbed")
    box(ax, 3.15, y - 0.18, 1.95, h + 0.36, "SAVSS Block\nx4", fc="#dcecff")
    box(ax, 5.45, y, 1.35, h, "MFS\nHead")
    box(ax, 7.15, y, 1.10, h, "Crack\nMask", fc="#f4f4f4")

    arrow(ax, (1.32, y + h / 2), (1.63, y + h / 2))
    arrow(ax, (2.92, y + h / 2), (3.13, y + h / 2))
    arrow(ax, (5.12, y + h / 2), (5.43, y + h / 2))
    arrow(ax, (6.82, y + h / 2), (7.13, y + h / 2))

    ax.text(4.12, y + 1.05, "SCSegamba backbone (kept fixed)", ha="center",
            fontsize=8.5, color="#2b5d8a", style="italic")

    # ---- callout 1: inside SAVSS ----
    c1y = 1.55
    box(ax, 2.55, c1y, 3.55, 0.95,
        "1  inside SAVSS:  GBC -> SnakeConv / PEN",
        fc="#fff4e5", ec="#c77b00", ls="--", fs=9.0)
    ax.text(2.65, c1y + 0.76, "block replacement", fontsize=7.5,
            color="#c77b00", style="italic")
    arrow(ax, (4.25, c1y + 0.95), (4.15, y - 0.19), ls="--", color="#c77b00")

    # ---- callout 2: head ----
    c2y = 5.25
    box(ax, 5.15, c2y, 3.95, 0.95,
        "2  head:  1x1 conv -> KAN\n     + edge aux. head  (train only)",
        fc="#fff4e5", ec="#c77b00", ls="--", fs=8.6)
    arrow(ax, (6.55, c2y), (6.15, y + h + 0.02), ls="--", color="#c77b00")

    # ---- callout 3: loss ----
    c3y = 1.55
    box(ax, 6.95, c3y, 3.40, 0.95,
        "3  loss:  BCE+Dice\n     + clDice / bottleneck-weighting",
        fc="#eef1ff", ec="#4a4ac0", ls="--", fs=8.6)
    arrow(ax, (8.10, c3y + 0.95), (7.95, y - 0.02), ls="--", color="#4a4ac0")

    # ---- footnote ----
    ax.text(0.25, 0.55,
            "All three groups of variants are training-time choices; "
            "components marked (train only) add no inference cost.",
            fontsize=8.0, color="0.35")
    ax.text(0.25, 0.22,
            "Only the SAVSS block, the segmentation head and the objective are varied; "
            "patch embedding and data pipeline are identical across all experiments.",
            fontsize=8.0, color="0.35")

    plt.tight_layout()
    p = os.path.join(OUT, "fig6_design_space.png")
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", p)


if __name__ == "__main__":
    main()
