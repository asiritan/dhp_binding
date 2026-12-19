#!/usr/bin/env python3
"""
plot_interaction_summary_comparison.py — replica-averaged interaction-type
summary (H-bond / hydrophobic / salt bridge / pi-stacking, % of frames) from
export_contact_summary.py's per-replica CSV output
(<prefix>_interaction_summary.csv).

Two kinds of output, both from the same replica-mean data:
  1. Per-model: interaction_summary_<system>.png -- same layout as the
     original per-replica plot_interaction_summary.py (grouped bars by
     residue, color = interaction type -- unchanged, kept distinct from the
     system/mutant colors below), but every bar is now a 4-replica mean with
     an SD error bar, one figure per system.
  2. All-models, one interaction type per figure:
     interaction_summary_all_models_<itype>.png -- x-axis = that type's own
     residues, bars grouped by SYSTEM (not interaction type) so every mutant
     is visible on the same axes at once. Split into separate figures rather
     than one compiled 2x2 grid (2026-12-19 user feedback: H-bond/
     Hydrophobic/Pi-stacking read better on their own; Salt bridge has no
     activity in this dataset and is skipped automatically).

8FD7_BEN's own cryo-EM numbering is remapped to the native-numbering
equivalent (REMAP_8FD7_TO_NATIVE, from plot_occupancy_bars.py) wherever a
mapping exists; a residue with no mapping is dropped from the *all-models*
cross-system panels (can't be placed on the shared native-numbering axis)
but kept, under its own resid, in 8FD7's *per-model* plot.

Mutant/system colors (the all-models panels, and the per-model plots'
x-label-by-domain is unaffected) match the project-wide key (apo/BEN
RMSD-RMSF comparison plots, HOLE2 Rank plots, and the Figure 6 docking
violin/bar figure) -- NOT plot_occupancy_bars.py's own (older, mismatched)
palette. Per-model plots' interaction-type colors (ITYPE_COLORS) are
unchanged -- those were never part of the mismatch.

Usage:
    python plot_interaction_summary_comparison.py --summary-dir ben_contact_summary_capped120 \\
        --output-dir interaction_summary_comparison
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

from plot_occupancy_bars import REMAP_8FD7_TO_NATIVE

SYSTEM_ORDER = ["WT_BEN", "E1135K_BEN", "G402S_BEN", "I1186T_BEN", "Q1060M_BEN", "8FD7_BEN"]
SYSTEM_COLORS = {
    "WT_BEN": "#E8DFC8", "E1135K_BEN": "#9ACD32", "G402S_BEN": "#228B22",
    "I1186T_BEN": "#6E3678", "Q1060M_BEN": "#007A82", "8FD7_BEN": "#808080",
}
ITYPE_COLORS = {
    "H-bond":       "#0072B2",
    "Hydrophobic":  "#E69F00",
    "Salt bridge":  "#009E73",
    "Pi-stacking":  "#CC79A7",
}
ITYPE_ORDER = list(ITYPE_COLORS.keys())
ITYPE_SLUG = {
    "H-bond": "hbond", "Hydrophobic": "hydrophobic",
    "Salt bridge": "saltbridge", "Pi-stacking": "pistacking",
}


def load_interaction_summary(summary_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(summary_dir, "**", "*_interaction_summary.csv"), recursive=True)):
        rows.append(pd.read_csv(csv))
    return pd.concat(rows, ignore_index=True)


def plot_per_model(df, system, out_dir, show_error=True):
    sub = df[df["system"] == system]
    stats = sub.groupby(["interaction", "resid"])["pct_frames"].agg(["mean", "std", "count"]).reset_index()
    resname = sub.drop_duplicates("resid").set_index("resid")["resname"].to_dict()

    resids = sorted(stats["resid"].unique())
    any_active = stats.groupby("resid")["mean"].max()
    resids = [r for r in resids if any_active.get(r, 0) > 0]
    if not resids:
        print(f"  {system}: no active interactions, skipping per-model plot.")
        return

    x = np.arange(len(resids))
    n_type = len(ITYPE_ORDER)
    width = 0.8 / n_type

    fig, ax = plt.subplots(figsize=(max(12, len(resids) * 0.6 + 3), 5))
    for ti, itype in enumerate(ITYPE_ORDER):
        means, stds = [], []
        for resid in resids:
            row = stats[(stats["interaction"] == itype) & (stats["resid"] == resid)]
            if len(row):
                means.append(row["mean"].values[0])
                stds.append(row["std"].values[0] if row["count"].values[0] > 1 else 0.0)
            else:
                means.append(0.0)
                stds.append(0.0)
        offset = (ti - n_type / 2 + 0.5) * width
        ax.bar(x + offset, means, width=width, yerr=stds if show_error else None, capsize=2,
               color=ITYPE_COLORS[itype], label=itype, edgecolor="k", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{resname.get(r,'?')}{r}" for r in resids], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("% of frames")
    ax.set_ylim(0, 110)
    err_note = "error bars = SD" if show_error else "no error bars"
    ax.set_title(f"{system} — replica-mean interaction-type summary (n=4 reps, {err_note})")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(title="Interaction", loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"interaction_summary_{system}{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_all_models_one_type(stats, resname, itype, out_dir, show_error=True):
    sub = stats[stats["interaction"] == itype]
    any_active = sub.groupby("resid")["mean"].max()
    resids = sorted([r for r in any_active.index if any_active[r] > 0])
    if not resids:
        print(f"  {itype}: no activity across any model, skipping.")
        return

    n_systems = len(SYSTEM_ORDER)
    width = 0.8 / n_systems
    x = np.arange(len(resids))

    fig, ax = plt.subplots(figsize=(max(10, len(resids) * 0.6 + 3), 5.5))
    for i, system in enumerate(SYSTEM_ORDER):
        means, stds = [], []
        for resid in resids:
            row = sub[(sub["system"] == system) & (sub["resid"] == resid)]
            if len(row):
                means.append(row["mean"].values[0])
                stds.append(row["std"].values[0] if row["count"].values[0] > 1 else 0.0)
            else:
                means.append(0.0)
                stds.append(0.0)
        offset = (i - (n_systems - 1) / 2) * width
        ax.bar(x + offset, means, width=width, yerr=stds if show_error else None, capsize=2,
               color=SYSTEM_COLORS[system], label=system.replace("_BEN", ""),
               edgecolor="k", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{resname.get(r,'?')}{r}" for r in resids], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("% of frames")
    ax.set_ylim(0, 110)
    err_note = "error bars = SD" if show_error else "no error bars"
    ax.set_title(f"{itype} — replica-averaged, all models (n=4 reps/system, {err_note})")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(title="System", loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"interaction_summary_all_models_{ITYPE_SLUG[itype]}{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_all_models(df, out_dir):
    is_8fd7 = df["system"] == "8FD7_BEN"
    mapped = df.loc[is_8fd7, "resid"].map(REMAP_8FD7_TO_NATIVE)
    df = df[~(is_8fd7 & mapped.isna())].copy()
    df.loc[df["system"] == "8FD7_BEN", "resid"] = df.loc[df["system"] == "8FD7_BEN", "resid"].map(
        REMAP_8FD7_TO_NATIVE)

    stats = df.groupby(["system", "interaction", "resid"])["pct_frames"].agg(["mean", "std", "count"]).reset_index()
    resname = df.drop_duplicates("resid").set_index("resid")["resname"].to_dict()

    for itype in ITYPE_ORDER:
        plot_all_models_one_type(stats, resname, itype, out_dir, show_error=True)
        plot_all_models_one_type(stats, resname, itype, out_dir, show_error=False)

    out_csv = os.path.join(out_dir, "interaction_summary_replica_mean.csv")
    stats.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_interaction_summary(args.summary_dir)

    for system in SYSTEM_ORDER:
        plot_per_model(df, system, args.output_dir, show_error=True)
        plot_per_model(df, system, args.output_dir, show_error=False)

    plot_all_models(df, args.output_dir)


if __name__ == "__main__":
    main()
