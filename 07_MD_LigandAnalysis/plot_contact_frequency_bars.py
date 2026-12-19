#!/usr/bin/env python3
"""
plot_contact_frequency_bars.py — replica-averaged ligand-contact frequency
scatter plot across all BEN systems, from export_contact_summary.py's per-
replica CSV output (<prefix>_contact_frequency.csv). Mirrors
plot_occupancy_bars.py's "all systems in one plot" pattern, but covers every
dynamically-detected contact residue (plot_contact_frequency.py's per-
replica figure), not just the curated H-bond/hydrophobic focus list.

A grouped bar chart was tried first but was too crowded across this many
residues (2026-12-19 user feedback) -- a scatter/errorbar plot (one point +
SD whisker per system per residue, small x-jitter so systems don't overlap)
reads far better at this density without dropping any residue.

Two domain-grouped violin attempts were tried and scrapped (2026-12-19
feedback): one with system on the x-axis (didn't read well), one with
residue on the x-axis and system as the "dots" within each violin (too few
points per residue -- 6 systems -- for a meaningful density shape). In their
place: the same scatter/errorbar style as the all-residue plot above, split
into one figure per repeat domain (DI/DII/DIII/DIV -- same residue windows
as md_utils.py's VSD_DOMAINS, just relabeled by repeat rather than "VSD",
since benidipine binds the DIII-DIV pore-module fenestration, not the
voltage-sensing S1-S4 helices those windows would imply).

Each point is the mean % of frames in contact across a system's 4 replicas
for one contact residue; whiskers are the across-replica SD. Residues are
restricted to the union of residues seen in >= min-systems-present systems
(a residue only detected as "in contact" in one mutant's noisy trajectory
would otherwise add a mostly-empty column) and ordered by WT's own mean
frequency, descending.

8FD7_BEN uses its own cryo-EM numbering -- remapped to the native-numbering
equivalent via REMAP_8FD7_TO_NATIVE (same mapping as plot_occupancy_bars.py)
for every resid that has one; a dynamically-detected 8FD7 contact residue
with no entry in that map is dropped (no literature-equivalent is known),
not silently mislabeled.

Mutant/system colors match the project-wide key (apo/BEN RMSD-RMSF
comparison plots, HOLE2 Rank plots, and the Figure 6 docking violin/bar
figure) -- NOT plot_occupancy_bars.py's own (older, mismatched) palette.

Usage:
    python plot_contact_frequency_bars.py --summary-dir ben_contact_summary_capped120 \\
        --output-prefix contact_frequency_bars/ben_capped120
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
from md_utils import VSD_DOMAINS, assign_domain

SYSTEM_ORDER = ["WT_BEN", "E1135K_BEN", "G402S_BEN", "I1186T_BEN", "Q1060M_BEN", "8FD7_BEN"]
SYSTEM_COLORS = {
    "WT_BEN": "#E8DFC8", "E1135K_BEN": "#9ACD32", "G402S_BEN": "#228B22",
    "I1186T_BEN": "#6E3678", "Q1060M_BEN": "#007A82", "8FD7_BEN": "#808080",
}

# Same residue windows as md_utils.py's VSD_DOMAINS, relabeled by repeat
# (DI-DIV) rather than "VSD" -- benidipine binds the DIII-DIV pore-module
# fenestration (S5-P-loop-S6), not the voltage-sensing S1-S4 helices those
# windows would otherwise imply.
DOMAIN_LABELS = {"VSD1": "DI", "VSD2": "DII", "VSD3": "DIII", "VSD4": "DIV"}
DOMAIN_ORDER = [DOMAIN_LABELS[k] for k in VSD_DOMAINS] + ["Linker"]
DOMAIN_SLUG = {"DI": "DI", "DII": "DII", "DIII": "DIII", "DIV": "DIV", "Linker": "linker"}


def domain_label(resid):
    name = assign_domain(resid)
    return DOMAIN_LABELS.get(name, "Linker")


def load_contact_frequency(summary_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(summary_dir, "**", "*_contact_frequency.csv"), recursive=True)):
        rows.append(pd.read_csv(csv))
    df = pd.concat(rows, ignore_index=True)

    is_8fd7 = df["system"] == "8FD7_BEN"
    mapped = df.loc[is_8fd7, "resid"].map(REMAP_8FD7_TO_NATIVE)
    df = df[~(is_8fd7 & mapped.isna())].copy()
    df.loc[df["system"] == "8FD7_BEN", "resid"] = df.loc[df["system"] == "8FD7_BEN", "resid"].map(
        REMAP_8FD7_TO_NATIVE)
    return df


def plot_scatter_one_domain(stats, resname, domain, resid_order, output_prefix, show_error=True):
    domain_resids = [r for r in resid_order if domain_label(r) == domain]
    if not domain_resids:
        print(f"  {domain}: no residues, skipping.")
        return

    wt_mean = stats[stats["system"] == "WT_BEN"].set_index("resid")["mean"]
    domain_resids = sorted(domain_resids, key=lambda r: -wt_mean.get(r, -1))

    n_systems = len(SYSTEM_ORDER)
    jitter = 0.11
    x = np.arange(len(domain_resids))

    fig, ax = plt.subplots(figsize=(max(6, len(domain_resids) * 0.4 + 3), 6))
    for i, system in enumerate(SYSTEM_ORDER):
        means, stds = [], []
        for resid in domain_resids:
            row = stats[(stats["system"] == system) & (stats["resid"] == resid)]
            if len(row):
                means.append(row["mean"].values[0])
                stds.append(row["std"].values[0] if row["count"].values[0] > 1 else 0.0)
            else:
                means.append(np.nan)
                stds.append(0.0)
        offset = (i - (n_systems - 1) / 2) * jitter
        ax.errorbar(x + offset, means, yerr=stds if show_error else None, fmt="o", markersize=5,
                    color=SYSTEM_COLORS[system], label=system.replace("_BEN", ""),
                    markeredgecolor="k", markeredgewidth=0.3,
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.9, linestyle="none")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{resname.get(r,'?')}{r}" for r in domain_resids], rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(domain_resids) - 0.4)
    ax.set_ylabel("% of frames in contact")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", linewidth=0.3, alpha=0.3)
    err_note = "whiskers = SD" if show_error else "no error bars"
    ax.set_title(f"{domain} — replica-averaged ligand-contact frequency\n"
                  f"(capped 120-segment window, n=4 reps/system, ordered by WT frequency, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = f"{output_prefix}_contact_frequency_scatter_{DOMAIN_SLUG[domain]}{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_scatter_by_domain(stats, resname, resid_order, output_prefix):
    domains_present = [d for d in DOMAIN_ORDER if any(domain_label(r) == d for r in resid_order)]
    for domain in domains_present:
        plot_scatter_one_domain(stats, resname, domain, resid_order, output_prefix, show_error=True)
        plot_scatter_one_domain(stats, resname, domain, resid_order, output_prefix, show_error=False)


def plot_violin_pooled_one_domain(df, stats, resname, domain, resid_order, output_prefix, show_error=True):
    """Per residue: one violin from ALL raw replicate values pooled across
    every system (up to 6 systems x 4 reps = 24 points) -- a real
    distribution, unlike the earlier per-residue violin attempt that only
    had 6 system-mean points per residue and was scrapped for it (2026-12-19
    feedback). Each system's own 4-replica mean is then overlaid as a
    colored dot (jittered, same positions as the scatter plot), so individual
    systems are still identifiable on top of the pooled shape."""
    domain_resids = [r for r in resid_order if domain_label(r) == domain]
    if not domain_resids:
        print(f"  {domain}: no residues, skipping pooled violin.")
        return

    wt_mean = stats[stats["system"] == "WT_BEN"].set_index("resid")["mean"]
    domain_resids = sorted(domain_resids, key=lambda r: -wt_mean.get(r, -1))

    n_systems = len(SYSTEM_ORDER)
    jitter = 0.11
    x = np.arange(len(domain_resids))

    fig, ax = plt.subplots(figsize=(max(6, len(domain_resids) * 0.5 + 3), 6))

    for xi, resid in enumerate(domain_resids):
        pooled = df.loc[df["resid"] == resid, "pct_frames"].dropna().to_numpy(dtype=float)
        if len(pooled) < 4:
            continue
        parts = ax.violinplot([pooled], positions=[xi], widths=0.85,
                               showmeans=False, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor("#BBBBBB")
            body.set_edgecolor("k")
            body.set_linewidth(0.4)
            body.set_alpha(0.5)

    for i, system in enumerate(SYSTEM_ORDER):
        means, stds = [], []
        for resid in domain_resids:
            row = stats[(stats["system"] == system) & (stats["resid"] == resid)]
            if len(row):
                means.append(row["mean"].values[0])
                stds.append(row["std"].values[0] if row["count"].values[0] > 1 else 0.0)
            else:
                means.append(np.nan)
                stds.append(0.0)
        offset = (i - (n_systems - 1) / 2) * jitter
        ax.errorbar(x + offset, means, yerr=stds if show_error else None, fmt="o", markersize=5,
                    color=SYSTEM_COLORS[system], label=system.replace("_BEN", ""),
                    markeredgecolor="k", markeredgewidth=0.3,
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.95, linestyle="none", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{resname.get(r,'?')}{r}" for r in domain_resids], rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(domain_resids) - 0.4)
    ax.set_ylabel("% of frames in contact")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", linewidth=0.3, alpha=0.3)
    err_note = "dot whiskers = SD" if show_error else "no error bars on dots"
    ax.set_title(f"{domain} — ligand-contact frequency\n"
                  f"(gray violin = all systems x replicas pooled per residue; dots = each system's "
                  f"replica mean, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = f"{output_prefix}_contact_frequency_violin_pooled_{DOMAIN_SLUG[domain]}{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_violin_pooled_by_domain(df, stats, resname, resid_order, output_prefix):
    domains_present = [d for d in DOMAIN_ORDER if any(domain_label(r) == d for r in resid_order)]
    for domain in domains_present:
        plot_violin_pooled_one_domain(df, stats, resname, domain, resid_order, output_prefix, show_error=True)
        plot_violin_pooled_one_domain(df, stats, resname, domain, resid_order, output_prefix, show_error=False)


def plot_scatter_all(stats, resname, resid_order, output_prefix, show_error=True):
    n_systems = len(SYSTEM_ORDER)
    jitter = 0.11
    x = np.arange(len(resid_order))

    fig, ax = plt.subplots(figsize=(max(14, len(resid_order) * 0.3 + 3), 6))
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
        offset = (i - (n_systems - 1) / 2) * jitter
        ax.errorbar(x + offset, means, yerr=stds if show_error else None, fmt="o", markersize=4.5,
                    color=SYSTEM_COLORS[system], label=system.replace("_BEN", ""),
                    markeredgecolor="k", markeredgewidth=0.3,
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.9, linestyle="none")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{resname.get(r,'?')}{r}" for r in resid_order], rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(resid_order) - 0.4)
    ax.set_ylabel("% of frames in contact")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", linewidth=0.3, alpha=0.3)
    err_note = "whiskers = SD" if show_error else "no error bars"
    ax.set_title("Replica-averaged ligand-contact frequency, all detected contact residues\n"
                  f"(capped 120-segment window, n=4 reps/system, ordered by WT frequency, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = f"{output_prefix}_contact_frequency_scatter{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary-dir", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--min-systems-present", type=int, default=2,
                     help="Only plot a residue if it's a detected contact residue in at least "
                          "this many systems (default 2) -- drops one-off noisy single-system hits.")
    args = ap.parse_args()

    df = load_contact_frequency(args.summary_dir)
    resname = df.drop_duplicates("resid").set_index("resid")["resname"].to_dict()

    stats = df.groupby(["system", "resid"])["pct_frames"].agg(["mean", "std", "count"]).reset_index()

    n_systems_per_resid = stats.groupby("resid")["system"].nunique()
    keep_resids = n_systems_per_resid[n_systems_per_resid >= args.min_systems_present].index

    wt_mean = stats[stats["system"] == "WT_BEN"].set_index("resid")["mean"]
    resid_order = sorted(keep_resids, key=lambda r: -wt_mean.get(r, -1))

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    plot_scatter_all(stats, resname, resid_order, args.output_prefix, show_error=True)
    plot_scatter_all(stats, resname, resid_order, args.output_prefix, show_error=False)

    out_csv = f"{args.output_prefix}_contact_frequency_replica_mean.csv"
    stats.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    plot_scatter_by_domain(stats, resname, resid_order, args.output_prefix)
    plot_violin_pooled_by_domain(df, stats, resname, resid_order, args.output_prefix)


if __name__ == "__main__":
    main()
