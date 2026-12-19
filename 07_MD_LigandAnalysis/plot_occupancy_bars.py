#!/usr/bin/env python3
"""
plot_occupancy_bars.py — replica-averaged H-bond / hydrophobic-contact
occupancy bar chart across all BEN systems, from
export_interaction_occupancy.py's per-replica CSV output
(<system>_rep<k>_occupancy.csv).

Each bar is the mean occupancy % across a system's 4 replicas for one focus
residue; error bars are the across-replica SD. Two panels: H-bond focus
residues (FOCUS_HBOND_RESIDS) and hydrophobic focus residues
(FOCUS_HYDROPHOBIC_RESIDS), x-axis grouped by residue so a system that loses
an interaction (e.g. Q1060M at GLN1060/SER1132) stands out as a near-zero bar
next to taller bars from the other systems at the same residue. Main-text
summary figure for the Q1060M H-bond-loss finding (2026-12 manuscript
session) — per-replica timeline plots (md_analysis.py's hbonds/hydrophobic/
interaction_summary plots) existed before this script, but no replica-
averaged or cross-system comparison did.

8FD7_BEN uses its own cryo-EM residue numbering (different from the
WT/mutant homology-model numbering it was aligned against — see
map_8fd7_residues.py). Its occupancy CSV rows are keyed by its own resids
(1036, 1040, 1112, ...); REMAP below gives the native-numbering equivalent
each one corresponds to (in the same order as run_ben_analysis_capped120.sh's
--hbond-resids/--hydrophobic-resids 8FD7 overrides), so 8FD7 appears in the
same x-axis group as the other systems. Treat 8FD7 bars as the aligned
structural equivalent, not a literal identical residue number.

Usage:
    python plot_occupancy_bars.py --occupancy-dir ben_occupancy_capped120 \\
        --output-prefix occupancy_bars/ben_capped120
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

# Native resid -> one-letter + number label (from md_utils.py FOCUS_HBOND_RESIDS /
# FOCUS_HYDROPHOBIC_RESIDS and the Wei et al. 2024 assignments cited there).
RESID_LABELS = {
    1056: "T1056", 1060: "Q1060*", 1132: "S1132",
    1046: "I1046", 1049: "I1049", 1053: "V1053", 1129: "F1129",
    1178: "M1178", 1181: "F1181", 1509: "M1509", 1513: "F1513",
}
# 8FD7's own numbering -> the native resid it was aligned to (map_8fd7_residues.py),
# in the same order as HBOND_RESIDS_8FD7 / HYDRO_RESIDS_8FD7 in run_ben_analysis_capped120.sh.
REMAP_8FD7_TO_NATIVE = {
    1036: 1056, 1040: 1060, 1112: 1132,
    1026: 1046, 1029: 1049, 1033: 1053, 1109: 1129,
    1158: 1178, 1161: 1181, 1461: 1509, 1465: 1513,
}

SYSTEM_ORDER = ["WT_BEN", "E1135K_BEN", "G402S_BEN", "I1186T_BEN", "Q1060M_BEN", "8FD7_BEN"]
SYSTEM_COLORS = {
    "WT_BEN": "#444444", "E1135K_BEN": "#0072B2", "G402S_BEN": "#E69F00",
    "I1186T_BEN": "#009E73", "Q1060M_BEN": "#D55E00", "8FD7_BEN": "#CC79A7",
}


def load_occupancy(occupancy_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(occupancy_dir, "*_occupancy.csv"))):
        rows.append(pd.read_csv(csv))
    df = pd.concat(rows, ignore_index=True)

    is_8fd7 = df["system"] == "8FD7_BEN"
    df.loc[is_8fd7, "resid"] = df.loc[is_8fd7, "resid"].map(REMAP_8FD7_TO_NATIVE)
    return df


def plot_panel(ax, df, interaction, resid_order, title):
    sub = df[df["interaction"] == interaction]
    stats = sub.groupby(["system", "resid"])["occupancy_pct"].agg(["mean", "std", "count"]).reset_index()

    n_systems = len(SYSTEM_ORDER)
    width = 0.8 / n_systems
    x = np.arange(len(resid_order))

    for i, system in enumerate(SYSTEM_ORDER):
        means, stds = [], []
        for resid in resid_order:
            row = stats[(stats["system"] == system) & (stats["resid"] == resid)]
            if len(row):
                means.append(row["mean"].values[0])
                stds.append(row["std"].values[0] if row["count"].values[0] > 1 else 0.0)
            else:
                means.append(np.nan)
                stds.append(0.0)
        offset = (i - (n_systems - 1) / 2) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=2,
               color=SYSTEM_COLORS[system], label=system.replace("_BEN", ""))

    ax.set_xticks(x)
    ax.set_xticklabels([RESID_LABELS[r] for r in resid_order])
    ax.set_ylabel("Occupancy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--occupancy-dir", required=True)
    ap.add_argument("--output-prefix", required=True)
    args = ap.parse_args()

    df = load_occupancy(args.occupancy_dir)

    hbond_resids = [1056, 1060, 1132]
    hydro_resids = [1046, 1049, 1053, 1129, 1178, 1181, 1509, 1513]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9))
    plot_panel(ax1, df, "hbonds", hbond_resids,
               "H-bond occupancy, focus residues (* = mutation site in Q1060M)")
    plot_panel(ax2, df, "hydrophobic", hydro_resids,
               "Hydrophobic-contact occupancy, focus residues")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
               title="System")
    fig.suptitle("Replica-averaged ligand-contact occupancy (capped 120-segment window, n=4 reps/system)")
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)
    path = f"{args.output_prefix}_occupancy_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    out_csv = f"{args.output_prefix}_occupancy_replica_mean.csv"
    summary = df.groupby(["system", "interaction", "resid"])["occupancy_pct"].agg(["mean", "std", "count"]).reset_index()
    summary.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
