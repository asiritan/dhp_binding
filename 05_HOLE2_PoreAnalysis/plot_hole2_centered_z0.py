#!/usr/bin/env python3
"""
plot_hole2_centered_z0.py

Alternative to the Rank1-frame-aligned plots: instead of shifting Rank2/3 by
one constant offset per rank, each individual model's own profile is
centered on its own (min+max)/2 midpoint (hole2_common.center_on_own_
midpoint), landing every curve, in every rank, at z~0 on its own terms. This
sidesteps needing any cross-rank frame alignment at all -- useful for
comparing profile *shape* (width, location of constriction relative to each
model's own span) rather than absolute position in a shared frame.

Writes one 2-panel (Nonrelaxed/Relaxed) figure per rank, plus one combined
all-ranks overlay (line style = rank, as in plot_hole2_combined_ranks.py).

Usage:
    python plot_hole2_centered_z0.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plot_style
plot_style.apply()

from hole2_common import WANTED_MODELS, MODEL_COLORS, RANK_STYLES, load_rank, center_on_own_midpoint

OUT_DIR = Path("plots_selected")
LINE_WIDTH = 2
ZOOM_Z_TOP, ZOOM_Z_BOTTOM = -55, 55  # symmetric around 0; covers every model's own-centered span


def _plot_one_rank(rank, out_file):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    legend_handles = {}
    for ax, group in zip(axes, ["Nonrelaxed", "Relaxed"]):
        data = load_rank(rank, group)
        for model in WANTED_MODELS:
            if model not in data:
                continue
            sub = center_on_own_midpoint(data[model])
            line, = ax.plot(sub["radius"], sub["z"], label=model,
                             linewidth=LINE_WIDTH, color=MODEL_COLORS[model])
            legend_handles[model] = line
        ax.set_xlabel("Pore Radius (Å)")
        ax.set_title(group)
        ax.set_ylim(ZOOM_Z_BOTTOM, ZOOM_Z_TOP)

    axes[0].set_ylabel("Z-Axis")
    ordered_handles = [legend_handles[m] for m in WANTED_MODELS if m in legend_handles]
    ordered_labels = [m for m in WANTED_MODELS if m in legend_handles]
    fig.legend(ordered_handles, ordered_labels, loc="center left",
               bbox_to_anchor=(1.0, 0.5), title="Model")

    fig.suptitle(f"Pore Radius Profile — Rank{rank} (Nonrelaxed vs Relaxed), each model centered at z=0")
    fig.tight_layout(rect=[0, 0, 0.98, 1])
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_file.resolve()}")
    plt.close(fig)


def _plot_combined(out_file):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for ax, group in zip(axes, ["Nonrelaxed", "Relaxed"]):
        for rank in (1, 2, 3):
            data = load_rank(rank, group)
            for model in WANTED_MODELS:
                if model not in data:
                    continue
                sub = center_on_own_midpoint(data[model])
                ax.plot(sub["radius"], sub["z"], label=model,
                        linewidth=LINE_WIDTH, color=MODEL_COLORS[model],
                        linestyle=RANK_STYLES[rank])
        ax.set_xlabel("Pore Radius (Å)")
        ax.set_title(group)
        ax.set_ylim(ZOOM_Z_BOTTOM, ZOOM_Z_TOP)

    axes[0].set_ylabel("Z-Axis")
    model_handles = [Line2D([0], [0], color=MODEL_COLORS[m], linewidth=LINE_WIDTH)
                      for m in WANTED_MODELS]
    rank_handles = [Line2D([0], [0], color="black", linewidth=LINE_WIDTH, linestyle=RANK_STYLES[r])
                     for r in (1, 2, 3)]
    model_legend = fig.legend(model_handles, WANTED_MODELS, loc="center left",
                               bbox_to_anchor=(1.0, 0.62), title="Model")
    fig.add_artist(model_legend)
    fig.legend(rank_handles, ["Rank1", "Rank2", "Rank3"], loc="center left",
               bbox_to_anchor=(1.0, 0.3), title="Rank")

    fig.suptitle("Pore Radius Profile — Ranks 1-3 (Nonrelaxed vs Relaxed), each model centered at z=0")
    fig.tight_layout(rect=[0, 0, 0.98, 1])
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_file.resolve()}")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for rank in (1, 2, 3):
        _plot_one_rank(rank, OUT_DIR / f"pore_radius_relaxed_vs_nonrelaxed_z0centered_Rank{rank}.png")
    _plot_combined(OUT_DIR / "pore_radius_relaxed_vs_nonrelaxed_z0centered_AllRanks.png")


if __name__ == "__main__":
    main()
