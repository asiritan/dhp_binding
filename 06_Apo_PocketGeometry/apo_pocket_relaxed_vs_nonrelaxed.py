#!/usr/bin/env python3
"""
apo_pocket_relaxed_vs_nonrelaxed.py -- for one mutant-vs-WT pocket-distance
comparison, show whether the Nonrelaxed (NR_R1) and Relaxed (R1_R) sets agree,
from apo_pocket_statistics.py's apo_pocket_distance_statistics.csv (already
computed Welch's t-test diffs + SE per pair, per variant -- no new trajectory
reads here).

Two views of the same question ("is the effect reproducible across the two
relaxation protocols?"):
  - grouped bar plot: NR_R1 vs R1_R delta (mutant-WT) side by side, for every
    pair significant (FDR<0.05) in EITHER variant, with error bars = SE of the
    difference (sqrt(sd_a^2/n_a + sd_b^2/n_b), the same quantity Welch's t-test
    itself uses in its denominator -- not a new/separate error estimate).
  - scatter plot: NR_R1 delta (x) vs R1_R delta (y) for ALL tested pairs, with
    a y=x reference line and Pearson r -- tight clustering near the diagonal
    argues the effect (whatever its sign/magnitude) is robust to the
    relaxation protocol, independent of which individual pairs cleared FDR.

Usage:
    python3 apo_pocket_relaxed_vs_nonrelaxed.py \\
        --stats-csv apo_statistics/apo_pocket_distance_statistics.csv \\
        --mutant I1186T --out-dir apo_pocket_diffs
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import plot_style
plot_style.apply()


def load_pair(stats_csv, mutant):
    df = pd.read_csv(stats_csv)
    sub = df[df["comparison"] == f"{mutant}_vs_WT"].copy()
    sub["se_diff"] = np.sqrt(sub["sd_a"] ** 2 / sub["n_a"] + sub["sd_b"] ** 2 / sub["n_b"])
    nr = sub[sub["variant"] == "NR_R1"].set_index(["resid_a_native", "resid_b_native"])
    r1 = sub[sub["variant"] == "R1_R"].set_index(["resid_a_native", "resid_b_native"])
    nr, r1 = nr.align(r1, join="inner")
    return nr, r1


def plot_grouped_bar(mutant, nr, r1, out_path):
    sig_either = nr.index[(nr["significant_fdr05"]) | (r1.loc[nr.index, "significant_fdr05"])]
    order = nr.loc[sig_either, "diff"].abs().sort_values(ascending=False).index
    labels = [f"{a}-{b}" for a, b in order]

    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(order)), 5))
    ax.bar(x - w / 2, nr.loc[order, "diff"], w, yerr=nr.loc[order, "se_diff"],
           capsize=3, label="Nonrelaxed (NR_R1)", color="#9ACD32", edgecolor="black")
    ax.bar(x + w / 2, r1.loc[order, "diff"], w, yerr=r1.loc[order, "se_diff"],
           capsize=3, label="Relaxed (R1_R)", color="#4C7A1F", edgecolor="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Δ mean distance, mutant − WT (Å)")
    ax.set_title(f"{mutant} − WT pocket-distance effect: Nonrelaxed vs Relaxed\n"
                 f"(residue pairs significant in either variant, FDR<0.05)")
    ax.legend()
    # Reserve room below the rotated x-tick labels before placing the footer,
    # so the footer doesn't sit on top of them (bbox_inches="tight" below
    # still captures both correctly once they no longer overlap).
    fig.subplots_adjust(bottom=0.32)
    fig.text(0.5, 0.02, "error bars = SE of the difference (Welch's t-test denominator)",
              ha="center", va="bottom", fontsize=8, style="italic")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_scatter(mutant, nr, r1, out_path):
    x, y = nr["diff"].to_numpy(), r1["diff"].to_numpy()
    both_sig = (nr["significant_fdr05"] & r1["significant_fdr05"]).to_numpy()
    r, _ = stats.pearsonr(x, y)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x[~both_sig], y[~both_sig], color="#999999", alpha=0.6,
               label="not significant in both", s=30)
    ax.scatter(x[both_sig], y[both_sig], color="#6E3678", edgecolor="black",
               label="significant in both (FDR<0.05)", s=50, zorder=3)
    lim = max(np.abs(x).max(), np.abs(y).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=1, label="y = x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Δ mean distance, Nonrelaxed (NR_R1), mutant − WT (Å)")
    ax.set_ylabel("Δ mean distance, Relaxed (R1_R), mutant − WT (Å)")
    ax.set_title(f"{mutant} − WT pocket-distance effect: reproducibility across\n"
                 f"relaxation protocol (Pearson r = {r:.2f}, n={len(x)} pairs)")
    ax.legend(loc="upper left")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats-csv", required=True)
    ap.add_argument("--mutant", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    nr, r1 = load_pair(args.stats_csv, args.mutant)
    plot_grouped_bar(args.mutant, nr, r1,
                      os.path.join(args.out_dir, f"{args.mutant}_vs_WT_NR_vs_R1_barplot.png"))
    plot_scatter(args.mutant, nr, r1,
                 os.path.join(args.out_dir, f"{args.mutant}_vs_WT_NR_vs_R1_scatter.png"))


if __name__ == "__main__":
    main()
