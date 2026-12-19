#!/usr/bin/env python3
"""
ben_replicate_comparison.py — replicate-averaged RMSD/RMSF/ligand-RMSF
comparison across BEN (benidipine-bound) systems, from export_rmsd_rmsf.py's
per-replica CSVs (ben_rmsd_rmsf_capped120/<system>_BEN_rep{0-3}/...).

Mirrors apo_replicate_comparison.py's approach (averages 4 replicas per
system, overlays all systems on one plot), extended with a ligand panel
since BEN systems have a bound ligand apo doesn't.

8FD7 uses a different native numbering (CLAUDE.md: offset -20 vs the other
5 systems for every focus residue) -- pocket-RMSF focus residues are aligned
by POSITION within the hbond/hydrophobic groups, not by raw resid, since
both the default and 8FD7 focus-residue lists are given in the same
ascending order within each category. Ligand atoms are aligned by
atom_name, confirmed identical across systems.

Outputs (--out-dir):
  ben_rmsd_comparison.png           mean +/- SD backbone & ligand RMSD vs
                                     time, one line per system
  ben_rmsf_comparison.png           mean +/- SD pocket focus-residue CA
                                     RMSF, grouped bars by system
  ben_rmsf_ligand_comparison.png    mean +/- SD per-atom ligand RMSF,
                                     grouped bars by system
  ben_rmsd_replica_mean.csv         long-format mean/SD table
  ben_rmsf_replica_mean.csv         long-format mean/SD table (pocket)
  ben_rmsf_ligand_replica_mean.csv  long-format mean/SD table (ligand atoms)

Usage:
    python ben_replicate_comparison.py --metrics-dir ben_rmsd_rmsf_capped120 \\
        --out-dir ben_replicate_comparison
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

SYSTEMS = ["WT", "E1135K", "G402S", "I1186T", "Q1060M", "8FD7"]
N_REPS = 4

SYSTEM_COLORS = {
    "WT": "#E8DFC8",
    "E1135K": "#9ACD32",
    "G402S": "#228B22",
    "I1186T": "#6E3678",
    "Q1060M": "#007A82",
    "8FD7": "#808080",
}
# WT's pale cream is illegible as a thin line/shaded band on a white
# background (fine for the bar charts, which have black edges) -- use a
# darker shade of the same hue for line+fill_between plots only.
# E1135K's YellowGreen is also too light/low-contrast as a thin line (same
# issue as WT above, 2026-12-18) -- darkened the same way (HSV, V lowered to
# 0.55; kept S high since the original wasn't washed out, just too bright).
LINE_COLORS = {**SYSTEM_COLORS, "WT": "#8C7E5B", "E1135K": "#698C23"}

# Benidipine functional-group regions, derived from real bond connectivity
# (inferred via a 1.75A heavy-atom distance cutoff from one MD frame's
# coordinates, WT_BEN topology.pdb) -- NOT guessed from atom names. This
# confirmed benidipine's actual structure here: the second ester is a
# 1-benzylpiperidin-3-yl group (a real piperidine ring), not an open
# propyl-dimethylaminobenzyl chain. Covers all 37 heavy atoms.
LIGAND_GROUPS = {
    "DHP core": ["C3", "C4", "C5", "C6", "C7", "C8", "N1", "C22"],
    "Methyl ester": ["C1", "O1", "C2", "O2"],
    "Ester linker": ["C9", "O3", "O4"],
    "Piperidine ring": ["C10", "C11", "C12", "C13", "N2", "C21"],
    "N-benzyl group": ["C14", "C15", "C16", "C17", "C18", "C19", "C20"],
    "Nitrophenyl": ["C23", "C24", "C25", "C26", "C27", "C28", "N3", "O5", "O6"],
}
LIGAND_GROUP_ORDER = list(LIGAND_GROUPS.keys())
ATOM_TO_GROUP = {a: g for g, atoms in LIGAND_GROUPS.items() for a in atoms}


def load_reps(metrics_dir, system, kind):
    dfs = []
    for rep in range(N_REPS):
        prefix = f"{system}_BEN_rep{rep}"
        path = os.path.join(metrics_dir, prefix, f"{kind}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        dfs.append(pd.read_csv(path))
    return dfs


def rmsd_mean_sd(dfs):
    n = min(len(d) for d in dfs)
    bb = np.stack([d["rmsd_backbone_A"].values[:n] for d in dfs])
    lig = np.stack([d["rmsd_ligand_A"].values[:n] for d in dfs])
    time_ns = dfs[0]["time_ns"].values[:n]
    return time_ns, bb.mean(0), bb.std(0), lig.mean(0), lig.std(0)


def focus_ordered(df):
    hbond = df[df["is_focus_hbond"]].sort_values("resid")
    hydrophobic = df[df["is_focus_hydrophobic"]].sort_values("resid")
    return pd.concat([hbond, hydrophobic], ignore_index=True)


def rmsf_pocket_mean_sd(dfs):
    ordered = [focus_ordered(d) for d in dfs]
    n = len(ordered[0])
    stacked = np.stack([d["rmsf_ca_A"].values[:n] for d in ordered])
    out = ordered[0][["resid", "resname"]].copy()
    out["rmsf_mean_A"] = stacked.mean(0)
    out["rmsf_sd_A"] = stacked.std(0)
    return out


def rmsf_ligand_mean_sd(dfs):
    ref = dfs[0].reset_index(drop=True)
    stacked = np.stack([d["rmsf_A"].values for d in dfs])
    out = ref[["atom_name", "element"]].copy()
    out["rmsf_mean_A"] = stacked.mean(0)
    out["rmsf_sd_A"] = stacked.std(0)
    return out


def rmsf_ligand_group_mean_sd(per_atom_df):
    """Collapse per-atom (already replica-averaged) RMSF into LIGAND_GROUPS
    regions: group mean/SD are the mean/SD of the atoms' per-atom means
    within that region (spread across the region, not across replicas)."""
    df = per_atom_df.copy()
    df["group"] = df["atom_name"].map(ATOM_TO_GROUP)
    g = df.groupby("group")["rmsf_mean_A"].agg(["mean", "std", "count"]).reindex(LIGAND_GROUP_ORDER)
    g["std"] = g["std"].fillna(0.0)  # groups with a single atom
    return g


def plot_rmsd_comparison(metrics_dir, out_dir, rows, show_error=True):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for system in SYSTEMS:
        dfs = load_reps(metrics_dir, system, "rmsd")
        time_ns, bb_m, bb_s, lig_m, lig_s = rmsd_mean_sd(dfs)
        color = LINE_COLORS[system]
        ax1.plot(time_ns, bb_m, color=color, lw=1.8, label=system, zorder=3)
        ax2.plot(time_ns, lig_m, color=color, lw=1.8, label=system, zorder=3)
        if show_error:
            ax1.fill_between(time_ns, bb_m - bb_s, bb_m + bb_s, color=color, alpha=0.18, linewidth=0, zorder=2)
            ax2.fill_between(time_ns, lig_m - lig_s, lig_m + lig_s, color=color, alpha=0.18, linewidth=0, zorder=2)
        if rows is not None:
            for t, m, s in zip(time_ns, bb_m, bb_s):
                rows.append({"system": system, "metric": "rmsd_backbone_A", "time_ns": t, "mean": m, "sd": s})
            for t, m, s in zip(time_ns, lig_m, lig_s):
                rows.append({"system": system, "metric": "rmsd_ligand_A", "time_ns": t, "mean": m, "sd": s})

    err_note = "shaded = SD" if show_error else "no error shading"
    ax1.set_ylabel("Backbone RMSD (Å)")
    ax1.set_title(f"Replicate-mean protein backbone RMSD (BEN-bound, n=4 reps/system, {err_note})")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax2.set_ylabel("Ligand (BEN) RMSD (Å)")
    ax2.set_xlabel("Time (ns)")
    ax2.set_title("Replicate-mean benidipine heavy-atom RMSD vs frame 0")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"ben_rmsd_comparison{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf_pocket_comparison(metrics_dir, out_dir, rows, show_error=True):
    results = {s: rmsf_pocket_mean_sd(load_reps(metrics_dir, s, "rmsf_pocket")) for s in SYSTEMS}
    ref = results["WT"]
    labels = [f"{row.resname}{row.resid}" for row in ref.itertuples()]
    x = np.arange(len(ref))
    width = 0.8 / len(SYSTEMS)

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.1), 5.5))
    for i, system in enumerate(SYSTEMS):
        df = results[system]
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        yerr = df["rmsf_sd_A"] if show_error else None
        ax.bar(x + offset, df["rmsf_mean_A"], width=width, yerr=yerr,
               color=SYSTEM_COLORS[system], label=system,
               edgecolor="k", linewidth=0.3,
               error_kw=dict(elinewidth=1.2, capsize=3, capthick=1.2, ecolor="black", zorder=5))
        if rows is not None:
            for label, row in zip(labels, df.itertuples()):
                rows.append({"system": system, "metric": "rmsf_ca_A", "pocket_site": label,
                             "mean": row.rmsf_mean_A, "sd": row.rmsf_sd_A})

    err_note = "error bars = SD" if show_error else "no error bars"
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Cα RMSF (Å)")
    ax.set_title(f"Replicate-mean pocket-residue Cα RMSF (BEN-bound, n=4 reps/system, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"ben_rmsf_comparison{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf_ligand_comparison(metrics_dir, out_dir, rows, show_error=True):
    results = {s: rmsf_ligand_mean_sd(load_reps(metrics_dir, s, "rmsf_ligand")) for s in SYSTEMS}
    ref = results["WT"]
    labels = list(ref["atom_name"])
    x = np.arange(len(ref))
    width = 0.8 / len(SYSTEMS)

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.35), 5.5))
    for i, system in enumerate(SYSTEMS):
        df = results[system]
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        yerr = df["rmsf_sd_A"] if show_error else None
        ax.bar(x + offset, df["rmsf_mean_A"], width=width, yerr=yerr,
               color=SYSTEM_COLORS[system], label=system,
               edgecolor="k", linewidth=0.3,
               error_kw=dict(elinewidth=1.2, capsize=3, capthick=1.2, ecolor="black", zorder=5))
        if rows is not None:
            for label, row in zip(labels, df.itertuples()):
                rows.append({"system": system, "metric": "rmsf_A", "atom_name": label,
                             "mean": row.rmsf_mean_A, "sd": row.rmsf_sd_A})

    err_note = "error bars = SD" if show_error else "no error bars"
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("RMSF (Å)")
    ax.set_title(f"Replicate-mean benidipine per-atom RMSF (n=4 reps/system, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"ben_rmsf_ligand_comparison{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf_ligand_grouped(metrics_dir, out_dir, rows, show_error=True):
    """Same per-atom ligand RMSF data as plot_rmsf_ligand_comparison, but
    collapsed to the 6 LIGAND_GROUPS functional regions -- 6 x-positions
    instead of 37, far less cluttered, no information discarded (full
    per-atom detail is still in ben_rmsf_ligand_comparison.png/CSV)."""
    per_atom = {s: rmsf_ligand_mean_sd(load_reps(metrics_dir, s, "rmsf_ligand")) for s in SYSTEMS}
    grouped = {s: rmsf_ligand_group_mean_sd(per_atom[s]) for s in SYSTEMS}

    x = np.arange(len(LIGAND_GROUP_ORDER))
    width = 0.8 / len(SYSTEMS)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, system in enumerate(SYSTEMS):
        g = grouped[system]
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        yerr = g["std"] if show_error else None
        ax.bar(x + offset, g["mean"], width=width, yerr=yerr,
               color=SYSTEM_COLORS[system], label=system,
               edgecolor="k", linewidth=0.3,
               error_kw=dict(elinewidth=1.2, capsize=3, capthick=1.2, ecolor="black", zorder=5))
        if rows is not None:
            for group_name, row in g.iterrows():
                rows.append({"system": system, "metric": "rmsf_A", "ligand_group": group_name,
                             "mean": row["mean"], "sd": row["std"], "n_atoms": int(row["count"])})

    err_note = "error bars = SD across atoms in each region" if show_error else "no error bars"
    ax.set_xticks(x)
    ax.set_xticklabels(LIGAND_GROUP_ORDER, rotation=20, ha="right")
    ax.set_ylabel("RMSF (Å)")
    ax.set_title(f"Replicate-mean benidipine RMSF by functional region\n(n=4 reps/system, {err_note})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    suffix = "" if show_error else "_noerrorbars"
    path = os.path.join(out_dir, f"ben_rmsf_ligand_grouped{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf_ligand_heatmap(metrics_dir, out_dir):
    """Complementary dense view: systems x functional regions, color = mean
    RMSF. Same group-level numbers as plot_rmsf_ligand_grouped, just laid
    out so every system/region cell is readable at a glance."""
    per_atom = {s: rmsf_ligand_mean_sd(load_reps(metrics_dir, s, "rmsf_ligand")) for s in SYSTEMS}
    grouped = {s: rmsf_ligand_group_mean_sd(per_atom[s]) for s in SYSTEMS}
    mat = np.array([[grouped[s].loc[g, "mean"] for g in LIGAND_GROUP_ORDER] for s in SYSTEMS])

    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(LIGAND_GROUP_ORDER)))
    ax.set_xticklabels(LIGAND_GROUP_ORDER, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(SYSTEMS)))
    ax.set_yticklabels(SYSTEMS)
    for i in range(len(SYSTEMS)):
        for j in range(len(LIGAND_GROUP_ORDER)):
            v = mat[i, j]
            color = "white" if v < mat.max() * 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean RMSF (Å)")
    ax.set_title("Replicate-mean benidipine RMSF by functional region (heatmap)")

    fig.tight_layout()
    path = os.path.join(out_dir, "ben_rmsf_ligand_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rmsd_rows, rmsf_rows, rmsf_lig_rows, rmsf_lig_group_rows = [], [], [], []
    plot_rmsd_comparison(args.metrics_dir, args.out_dir, rmsd_rows, show_error=True)
    plot_rmsd_comparison(args.metrics_dir, args.out_dir, None, show_error=False)
    plot_rmsf_pocket_comparison(args.metrics_dir, args.out_dir, rmsf_rows, show_error=True)
    plot_rmsf_pocket_comparison(args.metrics_dir, args.out_dir, None, show_error=False)
    plot_rmsf_ligand_comparison(args.metrics_dir, args.out_dir, rmsf_lig_rows, show_error=True)
    plot_rmsf_ligand_comparison(args.metrics_dir, args.out_dir, None, show_error=False)
    plot_rmsf_ligand_grouped(args.metrics_dir, args.out_dir, rmsf_lig_group_rows, show_error=True)
    plot_rmsf_ligand_grouped(args.metrics_dir, args.out_dir, None, show_error=False)
    plot_rmsf_ligand_heatmap(args.metrics_dir, args.out_dir)

    pd.DataFrame(rmsd_rows).to_csv(os.path.join(args.out_dir, "ben_rmsd_replica_mean.csv"), index=False)
    pd.DataFrame(rmsf_rows).to_csv(os.path.join(args.out_dir, "ben_rmsf_replica_mean.csv"), index=False)
    pd.DataFrame(rmsf_lig_rows).to_csv(os.path.join(args.out_dir, "ben_rmsf_ligand_replica_mean.csv"), index=False)
    pd.DataFrame(rmsf_lig_group_rows).to_csv(
        os.path.join(args.out_dir, "ben_rmsf_ligand_grouped_mean.csv"), index=False)
    print("Saved CSVs.")


if __name__ == "__main__":
    main()
