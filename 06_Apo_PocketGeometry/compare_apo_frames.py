"""
Compare pocket geometry across relaxed vs nonrelaxed models, across the 5
extracted stages (minimization / equilibration / production begin-middle-end).

Expects a folder of PDBs named "{label}_{stage}.pdb" as written by
extract_apo_frames.py, e.g.:
    WT_relaxed_minimization.pdb, WT_relaxed_equilibration.pdb,
    WT_relaxed_production_begin.pdb, ...
    WT_nonrelaxed_minimization.pdb, ...

Produces:
    1. A long-format CSV (one row per residue pair per label/stage) —
       easy to pivot/plot in Excel, Prism, or pandas later.
    2. A grid of small heatmaps: rows = relaxed/nonrelaxed, columns = stage,
       for one mutant at a time.

Usage:
    python compare_apo_frames.py --frames-dir ./frames \\
        --relaxed-label WT_relaxed --nonrelaxed-label WT_nonrelaxed \\
        --output wt_apo_pocket_comparison
"""

import argparse
import csv
import os

import numpy as np
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

from apo_utils import FOCUS_RESIDS, STAGES, load_single_frame, pocket_distance_matrix, resid_label


def _load_matrix(frames_dir, label, stage):
    path = os.path.join(frames_dir, f"{label}_{stage}.pdb")
    if not os.path.exists(path):
        print(f"  MISSING: {path} — skipping")
        return None, None, None
    u = load_single_frame(path)
    mat, resids = pocket_distance_matrix(u, FOCUS_RESIDS)
    labels = [resid_label(r, u) for r in resids]
    return mat, resids, labels


def compare(frames_dir, relaxed_label, nonrelaxed_label, output_prefix):
    rows = []          # long-format rows for the CSV
    matrices = {}       # (variant, stage) -> (mat, labels)

    for variant_name, label in [("relaxed", relaxed_label), ("nonrelaxed", nonrelaxed_label)]:
        for stage in STAGES:
            mat, resids, labels = _load_matrix(frames_dir, label, stage)
            if mat is None:
                continue
            matrices[(variant_name, stage)] = (mat, labels)
            for i, ri in enumerate(resids):
                for j, rj in enumerate(resids):
                    if j <= i:
                        continue
                    rows.append([label, variant_name, stage, labels[i], labels[j], f"{mat[i, j]:.3f}"])

    csv_path = f"{output_prefix}_long.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "variant", "stage", "residue_i", "residue_j", "distance_A"])
        w.writerows(rows)
    print(f"Wrote: {csv_path}")

    if not matrices:
        print("No frames found — skipping heatmap grid.")
        return

    n_stages = len(STAGES)
    fig, axes = plt.subplots(2, n_stages, figsize=(3.2 * n_stages, 7), squeeze=False)
    vmax = max(np.nanmax(m) for m, _ in matrices.values())

    for row_i, variant_name in enumerate(["relaxed", "nonrelaxed"]):
        for col_i, stage in enumerate(STAGES):
            ax = axes[row_i][col_i]
            key = (variant_name, stage)
            if key not in matrices:
                ax.axis("off")
                ax.set_title(f"{variant_name}\n{stage}\n(missing)", fontsize=9)
                continue
            mat, labels = matrices[key]
            im = ax.imshow(mat, cmap="viridis_r", vmin=0, vmax=vmax)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            # Tick labels stay small deliberately -- same panel-density
            # constraint as analyze_pub_frames.py's identical grid layout.
            if col_i == 0:
                ax.set_yticklabels(labels, fontsize=6)
            else:
                ax.set_yticklabels([])
            ax.set_xticklabels(labels, fontsize=6, rotation=90)
            ax.set_title(f"{variant_name} — {stage}", fontsize=9)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Min. heavy-atom distance (A)")
    fig.suptitle("Apo pocket geometry: relaxed vs nonrelaxed across stages")
    png_path = f"{output_prefix}_heatmap_grid.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote: {png_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames-dir", required=True)
    p.add_argument("--relaxed-label", required=True)
    p.add_argument("--nonrelaxed-label", required=True)
    p.add_argument("--output", default="apo_pocket_comparison")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare(args.frames_dir, args.relaxed_label, args.nonrelaxed_label, args.output)
