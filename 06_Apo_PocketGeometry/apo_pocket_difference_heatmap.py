#!/usr/bin/env python3
"""
apo_pocket_difference_heatmap.py — WT-minus-mutant pocket-geometry difference
heatmap, replica-averaged, from apo_trajectory_metrics.py's
<prefix>_pocket_distances.csv output (apo_metrics_plots.py's "pocket geometry
fingerprint" input, same FOCUS residue set/ordering).

For a given mutant + variant (nonrelaxed/relaxed), each of the mutant's and
WT's 4 replicas is first reduced to its own time-averaged pairwise min-distance
matrix (same calculation as apo_metrics_plots.py's plot_pocket_heatmap), then
averaged across replicas. The figure is (mutant replica-mean) minus (WT
replica-mean) for the same variant — positive (red) means the pair is farther
apart in the mutant than WT, negative (blue) means closer. This is the
main-text summary figure for findings like I1186T's S6III (M1178/F1181)
separation from the rest of the DIII-DIV fenestration pocket cluster (apo,
2026-12 manuscript session) — per-replica fingerprints only existed before
this script; no cross-replica or WT-vs-mutant comparison existed.

Purely descriptive (means only) — no significance testing. Statistics on
these differences across replicates are a separate, later task (see
next-session-todo-2026-12-14 memory, item 3).

Usage:
    python apo_pocket_difference_heatmap.py --metrics-dir apo_metrics_capped115 \\
        --mutant I1186T --wt WT --variant NR_R1 \\
        --output apo_pocket_diffs/I1186T_vs_WT_NR_R1_diff_heatmap.png
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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


def replica_mean_matrix(metrics_dir, system_prefix, resids=None):
    """Average each replica's own time-averaged pairwise min-distance matrix
    across all reps found for system_prefix (e.g. "I1186T_NR_R1"). Returns
    (mean_mat, n_reps, resids) with resids sorted ascending and shared across
    all reps (raises if a rep is missing one of the focus residues the others
    have, since that would silently bias the replica average)."""
    pattern = os.path.join(metrics_dir, f"{system_prefix}_rep*", f"{system_prefix}_rep*_pocket_distances.csv")
    rep_csvs = sorted(glob.glob(pattern))
    if not rep_csvs:
        raise FileNotFoundError(f"No pocket_distances.csv found for {system_prefix} under {metrics_dir}")

    mats = []
    for csv in rep_csvs:
        df = pd.read_csv(csv)
        rep_resids = sorted(set(df["resid_a_native"]) | set(df["resid_b_native"]))
        if resids is None:
            resids = rep_resids
        elif rep_resids != resids:
            raise ValueError(f"{csv} has residue set {rep_resids}, expected {resids}")
        n = len(resids)
        idx = {r: i for i, r in enumerate(resids)}
        mat = np.zeros((n, n))
        for (a, b), vals in df.groupby(["resid_a_native", "resid_b_native"])["distance_A"]:
            i, j = idx[a], idx[b]
            mat[i, j] = mat[j, i] = vals.mean()
        mats.append(mat)

    return np.mean(mats, axis=0), len(mats), resids


def load_significance(stats_csv, mutant, variant):
    """(resid_a, resid_b) -> True if significant_fdr05, from
    apo_pocket_statistics.py's apo_pocket_distance_statistics.csv, for one
    mutant_vs_WT comparison in one variant. Pairs are unordered here (the
    heatmap is symmetric), so both (a,b) and (b,a) are populated."""
    df = pd.read_csv(stats_csv)
    sub = df[(df["comparison"] == f"{mutant}_vs_WT") & (df["variant"] == variant)
              & (df["significant_fdr05"])]
    sig = set()
    for a, b in zip(sub["resid_a_native"], sub["resid_b_native"]):
        sig.add((a, b))
        sig.add((b, a))
    return sig


def plot_difference_heatmap(mutant, wt, variant, metrics_dir, output, stats_csv=None):
    mutant_prefix = f"{mutant}_{variant}"
    wt_prefix = f"{wt}_{variant}"

    wt_mat, n_wt, resids = replica_mean_matrix(metrics_dir, wt_prefix)
    mut_mat, n_mut, resids = replica_mean_matrix(metrics_dir, mutant_prefix, resids=resids)

    diff = mut_mat - wt_mat
    n = len(resids)
    labels = [str(r) for r in resids]

    sig_pairs = load_significance(stats_csv, mutant, variant) if stats_csv else set()

    # Fixed scale (not per-plot max) across every mutant/variant so the color
    # intensity is directly comparable between figures -- confirmed 2026-12-18
    # the largest observed |diff| across all mutants/variants is ~7.3A, so
    # +/-6A covers essentially the full range it needs to while staying a
    # clean round number; a handful of the largest I1186T cells saturate.
    vmax = 6.0
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    if sig_pairs:
        for i in range(n):
            for j in range(n):
                if i != j and (resids[i], resids[j]) in sig_pairs:
                    ax.text(j, i, "*", ha="center", va="center", fontsize=11,
                            fontweight="bold", color="black")
    ax.set_xticks(range(n))
    # Slightly smaller than base tick size -- 11 residues on a single ~7in panel.
    ax.set_xticklabels(labels, rotation=90, fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=10)
    for tick, r in zip(ax.get_xticklabels(), resids):
        tick.set_color(VSD_COLORS[assign_domain(r)])
    for tick, r in zip(ax.get_yticklabels(), resids):
        tick.set_color(VSD_COLORS[assign_domain(r)])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Δ mean distance, mutant − WT (Å)")

    variant_label = "Nonrelaxed" if variant == "NR_R1" else "Relaxed"
    ax.set_title(f"{mutant} − {wt} pocket geometry difference ({variant_label})")

    # Methodology/caveat notes as a separate figure-level footer (not part of the
    # title block above the plot), so they can be cropped off independently if
    # not wanted for a given use (main text vs. supplement).
    footer = f"n={n_mut} vs n={n_wt} replicas, time-averaged over capped production window"
    if stats_csv:
        footer += "  |  * = FDR<0.05, Welch's t-test, replica means"
    fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=8, style="italic")

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")

    # Flag the largest-magnitude pairs for a quick console summary.
    flat = []
    for i in range(n):
        for j in range(i + 1, n):
            flat.append((abs(diff[i, j]), diff[i, j], resids[i], resids[j]))
    flat.sort(reverse=True)
    print(f"  Top 5 |Δ| pairs: " + ", ".join(
        f"{a}-{b}: {d:+.2f}Å" for _, d, a, b in flat[:5]
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-dir", required=True,
                     help="Directory containing <system>_rep<k>/ subdirs (e.g. apo_metrics_capped115)")
    ap.add_argument("--mutant", required=True, help="e.g. I1186T")
    ap.add_argument("--wt", default="WT")
    ap.add_argument("--variant", required=True, choices=["NR_R1", "R1_R"],
                     help="NR_R1 = Nonrelaxed set, R1_R = Relaxed set")
    ap.add_argument("--output", required=True)
    ap.add_argument("--stats-csv", default=None,
                     help="apo_pocket_distance_statistics.csv from apo_pocket_statistics.py -- "
                          "if given, marks FDR<0.05 cells with an asterisk")
    args = ap.parse_args()

    plot_difference_heatmap(args.mutant, args.wt, args.variant, args.metrics_dir, args.output,
                             stats_csv=args.stats_csv)


if __name__ == "__main__":
    main()
