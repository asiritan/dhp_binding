#!/usr/bin/env python3
"""
apo_metrics_plots.py — per-replica plots from apo_trajectory_metrics.py's CSV output
(<prefix>_rmsd.csv, <prefix>_rmsf.csv, <prefix>_pocket_distances.csv).

Three plots per replica, matching the look of the BEN pipeline's plots
(4.5_Analysis/MD-LigandAnalysis/plot_*.py) for visual consistency across the
manuscript, with the same VSD1-4/Pore-Linker domain coloring (duplicated here
rather than imported, same as FOCUS_HBOND_RESIDS/FOCUS_HYDROPHOBIC_RESIDS are
kept in sync by hand between apo_utils.py and md_utils.py):

  <prefix>_rmsd.png            backbone + pocket-CA RMSD vs time
  <prefix>_rmsf.png            per-residue CA RMSF vs native resid, domain-colored,
                                focus (H-bond/hydrophobic) residues marked
  <prefix>_pocket_heatmap.png  time-averaged pocket-residue pairwise min-distance
                                matrix (the "pocket geometry fingerprint")

Usage:
    python apo_metrics_plots.py --metrics-dir apo_metrics/WT_NR_R1_rep0 \\
        --prefix WT_NR_R1_rep0 --output-dir plots/WT_NR_R1_rep0
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

VSD_DOMAINS = {
    "VSD1": (252, 446),
    "VSD2": (635, 792),
    "VSD3": (1033, 1197),
    "VSD4": (1393, 1532),
}
VSD_COLORS = {
    "VSD1": "#0072B2",
    "VSD2": "#E69F00",
    "VSD3": "#009E73",
    "VSD4": "#CC79A7",
    "Pore/Linker": "#999999",
}


def assign_domain(resid):
    for name, (lo, hi) in VSD_DOMAINS.items():
        if lo <= resid <= hi:
            return name
    return "Pore/Linker"


def plot_rmsd(rmsd_csv, output_prefix):
    df = pd.read_csv(rmsd_csv)
    # CSV stores time_ps (raw, matching frame_times.csv/check_frame_times.py
    # convention); converted to ns only here at the plot layer, same unit as
    # the BEN pipeline's plots (md_utils.py converts once at its own source).
    time_ns = df["time_ps"] / 1000.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Single color, not colored-by-time: time is already the x-axis in both
    # panels, so a time colormap on top of it was redundant (caught in
    # manuscript review, 2026-12-08).
    ax1.plot(time_ns, df["rmsd_backbone_A"], color="tab:blue", lw=1.0,
              marker="o", markersize=3)
    ax1.set_ylabel("Backbone RMSD (Å)")
    ax1.set_title("Global Backbone RMSD vs Frame 0")

    ax2.plot(time_ns, df["rmsd_pocket_ca_A"], color="tab:blue", lw=1.0,
              marker="o", markersize=3)
    ax2.set_ylabel("Pocket Cα RMSD (Å)")
    ax2.set_title("Pocket-Residue Cα RMSD (same superposition)")
    ax2.set_xlabel("Time (ns)")

    path = f"{output_prefix}_rmsd.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf(rmsf_csv, output_prefix):
    df = pd.read_csv(rmsf_csv).sort_values("resid_native")
    colors = [VSD_COLORS[assign_domain(r)] for r in df["resid_native"]]
    focus = df[df["is_focus_hbond"] | df["is_focus_hydrophobic"]].copy()

    # Two panels instead of one: the focus residues (1046-1060, 1129-1181,
    # 1509-1513) sit only a few residue numbers apart on the full ~1700-residue
    # x-axis, so inline annotations collided regardless of rotation/offset.
    # The top panel keeps the full-protein overview with no per-point labels;
    # the bottom panel re-plots only the focus residues on their own
    # categorical x-axis (same convention as the pocket-heatmap ticks), where
    # each gets enough width for a readable label.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [1.3, 1]})

    ax1.bar(df["resid_native"], df["rmsf_ca_A"], color=colors, width=1.0)
    for _, row in focus.iterrows():
        marker = "o" if row["is_focus_hbond"] else "^"
        ax1.scatter(row["resid_native"], row["rmsf_ca_A"], marker=marker,
                    color="black", s=20, zorder=5)
    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax1.legend(handles=patches, loc="upper left",
               bbox_to_anchor=(1.01, 1), borderaxespad=0, title="Domain")
    ax1.set_xlabel("Native residue number")
    ax1.set_ylabel("Cα RMSF (Å)")
    ax1.set_title("Per-Residue Cα RMSF, whole protein "
                  "(○ = H-bond focus, △ = hydrophobic focus; see panel below)")

    focus_colors = [VSD_COLORS[assign_domain(r)] for r in focus["resid_native"]]
    labels = [f"{row.resname}{row.resid_native}" for row in focus.itertuples()]
    x = np.arange(len(focus))
    ax2.bar(x, focus["rmsf_ca_A"], color=focus_colors, width=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha="right")
    ax2.set_ylabel("Cα RMSF (Å)")
    ax2.set_title("Pocket focus residues only (H-bond + hydrophobic)")

    path = f"{output_prefix}_rmsf.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_pocket_heatmap(dist_csv, output_prefix):
    """Each cell (i, j) is the minimum heavy-atom-to-heavy-atom distance between
    residue i and residue j, averaged over every frame of the replica's full
    production trajectory (left panel) or its std dev across frames (right
    panel) -- not a contact map or a probability, a literal distance in Å. The
    diagonal is 0 (a residue's distance to itself). Low/bright cells (left
    panel) mean two residues sit close together on average -- the shape of
    that pattern across all pocket residues is the "fingerprint": comparing
    the same cell between systems/stages/replicas shows whether the pocket
    opens, closes, or rearranges, without needing a 3D structure viewer. The
    right panel flags which pairs move the most during the run (high std)
    vs. which stay rigid (low std, often the diagonal neighbors already
    close in sequence).
    """
    df = pd.read_csv(dist_csv)
    resids = sorted(set(df["resid_a_native"]) | set(df["resid_b_native"]))
    n = len(resids)
    idx = {r: i for i, r in enumerate(resids)}

    mean_mat = np.zeros((n, n))
    std_mat = np.zeros((n, n))
    grouped = df.groupby(["resid_a_native", "resid_b_native"])["distance_A"]
    for (a, b), vals in grouped:
        i, j = idx[a], idx[b]
        mean_mat[i, j] = mean_mat[j, i] = vals.mean()
        std_mat[i, j] = std_mat[j, i] = vals.std()

    labels = [str(r) for r in resids]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, mat, title, cmap in (
        (axes[0], mean_mat, "Mean pairwise min distance (Å)", "viridis_r"),
        (axes[1], std_mat, "Std dev over trajectory (Å)", "magma"),
    ):
        im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(n))
        # Tick labels stay smaller than the shared base size deliberately: ~11
        # residues, rotated 90, in a ~6.5in-wide panel (two panels side by
        # side) -- the 11pt base size would collide at this density.
        ax.set_xticklabels(labels, rotation=90, fontsize=9)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=9)
        for tick, r in zip(ax.get_xticklabels(), resids):
            tick.set_color(VSD_COLORS[assign_domain(r)])
        for tick, r in zip(ax.get_yticklabels(), resids):
            tick.set_color(VSD_COLORS[assign_domain(r)])
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Pocket Geometry Fingerprint (full production trajectory)")
    path = f"{output_prefix}_pocket_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-dir", required=True,
                     help="Directory with <prefix>_rmsd.csv / _rmsf.csv / _pocket_distances.csv")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--output-dir", default=".")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_prefix = os.path.join(args.output_dir, args.prefix)

    rmsd_csv = os.path.join(args.metrics_dir, f"{args.prefix}_rmsd.csv")
    rmsf_csv = os.path.join(args.metrics_dir, f"{args.prefix}_rmsf.csv")
    dist_csv = os.path.join(args.metrics_dir, f"{args.prefix}_pocket_distances.csv")

    plot_rmsd(rmsd_csv, out_prefix)
    plot_rmsf(rmsf_csv, out_prefix)
    plot_pocket_heatmap(dist_csv, out_prefix)
    print("Done.")


if __name__ == "__main__":
    main()
