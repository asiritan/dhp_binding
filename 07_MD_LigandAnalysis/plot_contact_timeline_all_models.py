#!/usr/bin/env python3
"""
plot_contact_timeline_all_models.py — combined "time vs. residue, across all
replicas for all models" contact-timeline figure (2026-12-19 request), from
export_contact_timeline.py's per-replica frame-by-frame CSVs
(<prefix>_contact_timeline.csv).

Layout (per the 2026-12-19 design choice: compact, not 24 rows/residue):
each focus residue gets one row PER MODEL (6 rows, not 24) -- within a row,
shading at each time point is the FRACTION of that model's 4 replicas in
contact at that frame (0/4 light .. 4/4 dark), not a strict per-replica
binary. Residue blocks are separated by a thin rule; each residue's own
label is colored by domain (VSD_COLORS, matching the single-model
plot_hbonds.py/plot_hydrophobic.py convention) and each model row's label is
colored by SYSTEM_COLORS (the project-wide mutant palette), since system
identity is what's new here.

A semi-transparent 0-100% bar (system-colored) is drawn directly over the
right edge of the SAME timeline axes -- one segment per model row, showing
that model's overall replica-mean % of frames in contact for that residue
(the same number plot_contact_frequency_bars.py reports) -- instead of a
separate side panel, per the 2026-12-19 request.

Usage:
    python plot_contact_timeline_all_models.py --timeline-dir ben_contact_timeline_capped120 \\
        --output-prefix contact_timeline_all_models/ben_capped120
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

import plot_style
plot_style.apply()

from md_utils import VSD_COLORS, assign_domain
from plot_occupancy_bars import REMAP_8FD7_TO_NATIVE

SYSTEM_ORDER = ["WT_BEN", "E1135K_BEN", "G402S_BEN", "I1186T_BEN", "Q1060M_BEN", "8FD7_BEN"]
SYSTEM_COLORS = {
    "WT_BEN": "#E8DFC8", "E1135K_BEN": "#9ACD32", "G402S_BEN": "#228B22",
    "I1186T_BEN": "#6E3678", "Q1060M_BEN": "#007A82", "8FD7_BEN": "#808080",
}
BAR_ALPHA = 0.45
BAR_FRACTION_OF_ROW = 0.42   # how far the overlay bar's max (100%) reaches into the row height


def load_contact_timeline(timeline_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(timeline_dir, "**", "*_contact_timeline.csv"), recursive=True)):
        rows.append(pd.read_csv(csv))
    df = pd.concat(rows, ignore_index=True)

    # 8FD7 was exported under its own PDB numbering, not the native/UniProt
    # numbering the other 5 (AF2) systems use -- without remapping, its focus
    # residues land in their own separate blocks instead of the shared ones
    # (2026-12-19 feedback: doubled the H-bond/hydrophobic residue blocks).
    is_8fd7 = df["system"] == "8FD7_BEN"
    mapped = df.loc[is_8fd7, "resid"].map(REMAP_8FD7_TO_NATIVE)
    df = df[~(is_8fd7 & mapped.isna())].copy()
    df.loc[df["system"] == "8FD7_BEN", "resid"] = df.loc[df["system"] == "8FD7_BEN", "resid"].map(
        REMAP_8FD7_TO_NATIVE)
    return df


def plot_one_interaction(df, interaction, output_prefix):
    sub = df[df["interaction"] == interaction]
    if not len(sub):
        print(f"  {interaction}: no data, skipping.")
        return

    resids = sorted(sub["resid"].unique())
    resname = sub.drop_duplicates("resid").set_index("resid")["resname"].to_dict()
    times = np.sort(sub["time_ns"].unique())
    n_frames = len(times)
    n_systems = len(SYSTEM_ORDER)
    n_rows = len(resids) * n_systems

    # image[row, frame] = fraction of that model's 4 replicas in contact
    image = np.full((n_rows, n_frames), np.nan)
    overall_pct = {}   # (resid, system) -> replica-mean % of frames in contact

    for ri, resid in enumerate(resids):
        for si, system in enumerate(SYSTEM_ORDER):
            row_idx = ri * n_systems + si
            cell = sub[(sub["resid"] == resid) & (sub["system"] == system)]
            if not len(cell):
                overall_pct[(resid, system)] = np.nan
                continue
            n_reps = cell["rep"].nunique()
            frac = cell.groupby("frame_idx")["in_contact"].sum() / max(n_reps, 1)
            frac = frac.reindex(range(n_frames), fill_value=0.0)
            image[row_idx, :] = frac.to_numpy()
            overall_pct[(resid, system)] = cell["in_contact"].mean() * 100

    fig_h = max(4, n_rows * 0.28 + 2)
    fig, ax = plt.subplots(figsize=(18, fig_h))
    ax.imshow(image, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
              extent=[times.min(), times.max(), -0.5, n_rows - 0.5], interpolation="nearest")
    time_ticks = [t for t in ax.get_xticks() if times.min() <= t <= times.max()]

    # Semi-transparent system-colored overlay bar in a dedicated gutter appended
    # to the right of the real time axis (NOT drawn over the timeline itself,
    # so no real data is obscured) -- one bar per row, width proportional to
    # that model's overall % of frames in contact for this residue.
    t_span = times.max() - times.min()
    gutter_width = t_span * BAR_FRACTION_OF_ROW
    gutter_start = times.max() + t_span * 0.02
    for ri, resid in enumerate(resids):
        for si, system in enumerate(SYSTEM_ORDER):
            row_idx = ri * n_systems + si
            pct = overall_pct[(resid, system)]
            if np.isnan(pct):
                continue
            width = gutter_width * (pct / 100.0)
            ax.barh(row_idx, width, left=gutter_start, height=0.9,
                    color=to_rgba(SYSTEM_COLORS[system], BAR_ALPHA),
                    edgecolor="none", zorder=2)
    ax.plot([gutter_start, gutter_start], [-0.5, n_rows - 0.5],
            color="k", linewidth=0.7, zorder=3)
    ax.set_xlim(times.min(), gutter_start + gutter_width)
    ax.set_xticks(time_ticks)

    # Dedicated tick axis for the gutter (0/50/100%), instead of hard-to-read
    # text crammed at the data edge -- a proper axis reads much better.
    def _to_pct(x):
        return (x - gutter_start) / gutter_width * 100

    def _from_pct(p):
        return gutter_start + p / 100 * gutter_width

    ax_pct = ax.secondary_xaxis(0, functions=(_to_pct, _from_pct))
    ax_pct.set_xticks([0, 50, 100])
    ax_pct.set_xticklabels(["0%", "50%", "100%"], fontsize=8)
    ax_pct.tick_params(length=3)

    # Y labels: one per (residue, model) row, colored by system; a residue-domain-colored
    # label + separator line marks each residue block.
    yticks, yticklabels, ycolors = [], [], []
    for ri, resid in enumerate(resids):
        for si, system in enumerate(SYSTEM_ORDER):
            row_idx = ri * n_systems + si
            yticks.append(row_idx)
            yticklabels.append(system.replace("_BEN", ""))
            ycolors.append(SYSTEM_COLORS[system])
        if ri > 0:
            ax.axhline(ri * n_systems - 0.5, color="k", linewidth=0.8, alpha=0.6)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=7)
    for tick, col in zip(ax.get_yticklabels(), ycolors):
        tick.set_color(col)

    # Residue block labels on a secondary axis to the left, colored by domain.
    ax2 = ax.secondary_yaxis(-0.09)
    block_centers = [ri * n_systems + (n_systems - 1) / 2 for ri in range(len(resids))]
    block_labels = [f"{resname.get(r,'?')}{r}" for r in resids]
    block_colors = [VSD_COLORS[assign_domain(r)] for r in resids]
    ax2.set_yticks(block_centers)
    ax2.set_yticklabels(block_labels, fontsize=9, fontweight="bold")
    for tick, col in zip(ax2.get_yticklabels(), block_colors):
        tick.set_color(col)
    ax2.tick_params(length=0)

    ax.set_xlabel("Time (ns)")
    ax.set_title(f"{interaction} — contact timeline, all models x replicas")

    fig.text(0.5, -0.01,
              "Shading = fraction of 4 replicas in contact. Residue label = domain, row label = system. "
              "Right gutter = that model's own % of frames in contact.",
              ha="center", va="top", fontsize=8.5)

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    slug = interaction.lower().replace(" ", "").replace("-", "")
    path = f"{output_prefix}_timeline_all_models_{slug}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeline-dir", required=True)
    ap.add_argument("--output-prefix", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    df = load_contact_timeline(args.timeline_dir)

    for interaction in ["H-bond", "Hydrophobic"]:
        plot_one_interaction(df, interaction, args.output_prefix)


if __name__ == "__main__":
    main()
