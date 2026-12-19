"""
Pocket-geometry fingerprint across the Stampede3 `pub_frames_L1158` set:
all 5 mutants x relaxed/nonrelaxed x 4 replicas x 5 time-matched stages,
picked by simulation time with `pick_frames.py` (see CLAUDE.md).

Supersedes compare_apo_frames.py for this dataset: that script compares one
relaxed label against one nonrelaxed label, each a single frame. This script
averages over the 4 replicas per system and covers all 5 mutants in one run,
using the `<system>_rep<k>_<tag>.pdb` naming `pick_frames.py` writes rather
than the `{label}_{stage}.pdb` naming `extract_apo_frames.py` writes.

Expects --frames-dir to contain files named:
    <MUT>_NR_R1_rep<k>_<tag>.pdb      (nonrelaxed)
    <MUT>_R1_R_rep<k>_<tag>.pdb       (relaxed)
for k in --reps (default 0-3) and tag in TAGS below.

Usage:
    python analyze_pub_frames.py --frames-dir /path/to/pub_frames_L1158 \\
        --out-prefix apo_pocket_pub_frames_L1158
"""

import argparse
import csv
import os

import numpy as np
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

from apo_utils import FOCUS_RESIDS, load_single_frame, pocket_distance_matrix, resid_label

MUTANTS = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
TAGS = ["1_min", "2_eq", "3_prod_start", "4_prod_mid", "5_prod_end"]
VARIANT_SYSTEM = {"nonrelaxed": "{mut}_NR_R1", "relaxed": "{mut}_R1_R"}

# pick_frames2.py / make_bundle.py actually write into <set_dir>/<system>/<file>,
# not flat into frames_dir as this script originally assumed.
VARIANT_SET_DIR = {"nonrelaxed": "MD_R1_Nonrelaxed_03-2026", "relaxed": "MD_R1-Relaxed_03-2026"}


def _frame_path(frames_dir, variant, system, rep, tag):
    fname = f"{system}_rep{rep}_{tag}.pdb"
    nested = os.path.join(frames_dir, VARIANT_SET_DIR[variant], system, fname)
    if os.path.exists(nested):
        return nested
    return os.path.join(frames_dir, fname)  # fallback: flat layout


def _load_matrix(path, variant):
    if not os.path.exists(path):
        return None, None, None
    u = load_single_frame(path)
    mat, resids = pocket_distance_matrix(u, FOCUS_RESIDS, variant=variant)
    labels = [resid_label(r, u, variant=variant) for r in resids]
    return mat, resids, labels


def analyze(frames_dir, out_prefix, mutants, reps):
    long_rows = []            # one row per mutant/variant/rep/tag/residue-pair
    mean_matrices = {}        # (mutant, variant, tag) -> (mean_mat, sd_mat, labels)
    labels_by_key = {}

    for mut in mutants:
        for variant, system_tpl in VARIANT_SYSTEM.items():
            system = system_tpl.format(mut=mut)
            for tag in TAGS:
                per_rep_mats = []
                labels = None
                for rep in reps:
                    path = _frame_path(frames_dir, variant, system, rep, tag)
                    mat, resids, lbls = _load_matrix(path, variant)
                    if mat is None:
                        print(f"  MISSING: {path} — skipping this replica")
                        continue
                    if labels is None:
                        labels = lbls
                    per_rep_mats.append(mat)
                    for i, ri in enumerate(resids):
                        for j, rj in enumerate(resids):
                            if j <= i:
                                continue
                            long_rows.append([mut, variant, rep, tag, lbls[i], lbls[j],
                                               f"{mat[i, j]:.3f}"])
                if not per_rep_mats:
                    print(f"  No replicas found for {system} / {tag} — skipping")
                    continue
                stacked = np.stack(per_rep_mats, axis=0)
                mean_mat = np.nanmean(stacked, axis=0)
                sd_mat = np.nanstd(stacked, axis=0)
                key = (mut, variant, tag)
                mean_matrices[key] = (mean_mat, sd_mat)
                labels_by_key[key] = labels
                print(f"  {system} / {tag}: averaged {len(per_rep_mats)}/{len(reps)} replicas")

    long_csv = f"{out_prefix}_long.csv"
    with open(long_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mutant", "variant", "rep", "tag", "residue_i", "residue_j", "distance_A"])
        w.writerows(long_rows)
    print(f"Wrote: {long_csv}")

    mean_csv = f"{out_prefix}_replica_mean.csv"
    with open(mean_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mutant", "variant", "tag", "residue_i", "residue_j",
                     "mean_distance_A", "sd_distance_A", "n_reps"])
        for (mut, variant, tag), (mean_mat, sd_mat) in mean_matrices.items():
            labels = labels_by_key[(mut, variant, tag)]
            n_reps = sum(1 for rep in reps
                         if os.path.exists(_frame_path(frames_dir, variant, VARIANT_SYSTEM[variant].format(mut=mut), rep, tag)))
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if j <= i:
                        continue
                    w.writerow([mut, variant, tag, labels[i], labels[j],
                                f"{mean_mat[i, j]:.3f}", f"{sd_mat[i, j]:.3f}", n_reps])
    print(f"Wrote: {mean_csv}")

    if not mean_matrices:
        print("No frames found at all — skipping heatmap grids.")
        return

    vmax = max(np.nanmax(m) for m, _ in mean_matrices.values())
    for mut in mutants:
        keys_present = [(mut, variant, tag) for variant in ("relaxed", "nonrelaxed") for tag in TAGS
                         if (mut, variant, tag) in mean_matrices]
        if not keys_present:
            continue
        fig, axes = plt.subplots(2, len(TAGS), figsize=(3.2 * len(TAGS), 7), squeeze=False)
        for row_i, variant in enumerate(["relaxed", "nonrelaxed"]):
            for col_i, tag in enumerate(TAGS):
                ax = axes[row_i][col_i]
                key = (mut, variant, tag)
                if key not in mean_matrices:
                    ax.axis("off")
                    ax.set_title(f"{variant}\n{tag}\n(missing)", fontsize=9)
                    continue
                mean_mat, _sd_mat = mean_matrices[key]
                labels = labels_by_key[key]
                im = ax.imshow(mean_mat, cmap="viridis_r", vmin=0, vmax=vmax)
                ax.set_xticks(range(len(labels)))
                ax.set_yticks(range(len(labels)))
                # Tick labels stay small deliberately: ~11 residues, rotated 90,
                # inside a 3.2in-wide panel -- the shared style's base tick size
                # (11pt) would overlap/run off at this panel width.
                if col_i == 0:
                    ax.set_yticklabels(labels, fontsize=6)
                else:
                    ax.set_yticklabels([])
                ax.set_xticklabels(labels, fontsize=6, rotation=90)
                ax.set_title(f"{variant} — {tag}", fontsize=9)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6,
                      label="Mean min. heavy-atom distance (A), 4 reps")
        fig.suptitle(f"{mut}: apo pocket geometry, relaxed vs nonrelaxed across stages")
        png_path = f"{out_prefix}_{mut}_heatmap_grid.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote: {png_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames-dir", required=True, help="Folder with <system>_rep<k>_<tag>.pdb files")
    p.add_argument("--out-prefix", default="apo_pocket_pub_frames")
    p.add_argument("--mutants", nargs="+", default=MUTANTS, help=f"default: {MUTANTS}")
    p.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2, 3])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.frames_dir, args.out_prefix, args.mutants, args.reps)
