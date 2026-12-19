#!/usr/bin/env python3
"""
apo_replicate_comparison.py — replicate-averaged RMSD/RMSF comparison across
apo systems, from apo_trajectory_metrics.py's per-replica CSVs
(apo_metrics_capped115/<system>_<variant>_rep{0-3}/..._rmsd.csv / _rmsf.csv).

Unlike apo_metrics_plots.py (one plot per replica), this averages each
system's 4 replicas and overlays all 5 systems (WT + 4 mutants) on one plot
per variant, so trends can be compared directly across mutants and across
relaxed vs nonrelaxed.

Outputs (--out-dir):
  apo_rmsd_comparison_<variant>.png   mean +/- SD backbone & pocket-CA RMSD vs
                                       time, one line per system
  apo_rmsf_comparison_<variant>.png   mean +/- SD pocket focus-residue CA
                                       RMSF, grouped bars by system
  apo_rmsd_replica_mean.csv           long-format mean/SD table (both variants)
  apo_rmsf_replica_mean.csv           long-format mean/SD table (both variants)

Usage:
    python apo_replicate_comparison.py --metrics-dir apo_metrics_capped115 \\
        --out-dir apo_replicate_comparison
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

SYSTEMS = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
VARIANTS = ["NR_R1", "R1_R"]
N_REPS = 4

SYSTEM_COLORS = {
    "WT": "#E8DFC8",
    "E1135K": "#9ACD32",
    "G402S": "#228B22",
    "I1186T": "#6E3678",
    "Q1060M": "#007A82",
}
# WT's pale cream is illegible as a thin line/shaded band on a white
# background (fine for the bar charts, which have black edges) -- use a
# darker shade of the same hue for line+fill_between plots only.
# E1135K's YellowGreen is also too light/low-contrast as a thin line (same
# issue as WT above, 2026-12-18) -- darkened the same way (HSV, V lowered to
# 0.55; kept S high since the original wasn't washed out, just too bright).
LINE_COLORS = {**SYSTEM_COLORS, "WT": "#8C7E5B", "E1135K": "#698C23"}


def load_reps(metrics_dir, system, variant, kind):
    dfs = []
    for rep in range(N_REPS):
        prefix = f"{system}_{variant}_rep{rep}"
        path = os.path.join(metrics_dir, prefix, f"{prefix}_{kind}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        dfs.append(pd.read_csv(path))
    return dfs


SPIKE_THRESHOLD_A = 8.0  # single-frame re-imaging artifacts (e.g. E1135K_NR_R1
                          # rep3 frame 249, 40A vs ~2.5A neighbors) snap back to
                          # baseline the very next frame; mask them out of the
                          # replicate mean/SD rather than let one frame dominate.


def _despike(arr):
    arr = arr.copy()
    arr[arr > SPIKE_THRESHOLD_A] = np.nan
    return arr


def rmsd_mean_sd(dfs):
    # Average by frame_index, not raw time_ps: replicas are time-matched to
    # within the project's allowed deviation (CLAUDE.md, <= 50 ps), and all
    # capped-115ns replicas have the same row count, so frame_index lines up.
    n = min(len(d) for d in dfs)
    bb = np.stack([_despike(d["rmsd_backbone_A"].values[:n]) for d in dfs])
    pk = np.stack([_despike(d["rmsd_pocket_ca_A"].values[:n]) for d in dfs])
    time_ns = dfs[0]["time_ps"].values[:n] / 1000.0
    return time_ns, np.nanmean(bb, 0), np.nanstd(bb, 0), np.nanmean(pk, 0), np.nanstd(pk, 0)


def rmsf_mean_sd(dfs):
    ref = dfs[0].sort_values("resid_native").reset_index(drop=True)
    stacked = np.stack([d.sort_values("resid_native")["rmsf_ca_A"].values for d in dfs])
    out = ref[["resid_native", "resname", "is_focus_hbond", "is_focus_hydrophobic"]].copy()
    out["rmsf_mean_A"] = stacked.mean(0)
    out["rmsf_sd_A"] = stacked.std(0)
    return out


def plot_rmsd_comparison(metrics_dir, variant, out_dir, rows):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for system in SYSTEMS:
        dfs = load_reps(metrics_dir, system, variant, "rmsd")
        time_ns, bb_m, bb_s, pk_m, pk_s = rmsd_mean_sd(dfs)
        color = LINE_COLORS[system]
        ax1.plot(time_ns, bb_m, color=color, lw=1.2, label=system)
        ax1.fill_between(time_ns, bb_m - bb_s, bb_m + bb_s, color=color, alpha=0.15)
        ax2.plot(time_ns, pk_m, color=color, lw=1.2, label=system)
        ax2.fill_between(time_ns, pk_m - pk_s, pk_m + pk_s, color=color, alpha=0.15)
        for t, m, s in zip(time_ns, bb_m, bb_s):
            rows.append({"variant": variant, "system": system, "metric": "rmsd_backbone_A",
                         "time_ns": t, "mean": m, "sd": s})
        for t, m, s in zip(time_ns, pk_m, pk_s):
            rows.append({"variant": variant, "system": system, "metric": "rmsd_pocket_ca_A",
                         "time_ns": t, "mean": m, "sd": s})

    ax1.set_ylabel("Backbone RMSD (Å)")
    ax1.set_title(f"Replicate-mean global backbone RMSD ({variant}, n=4 reps/system, shaded = SD)")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax2.set_ylabel("Pocket Cα RMSD (Å)")
    ax2.set_xlabel("Time (ns)")
    ax2.set_title("Replicate-mean pocket-residue Cα RMSD (same superposition)")

    fig.tight_layout()
    path = os.path.join(out_dir, f"apo_rmsd_comparison_{variant}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_rmsf_comparison(metrics_dir, variant, out_dir, rows):
    results = {s: rmsf_mean_sd(load_reps(metrics_dir, s, variant, "rmsf")) for s in SYSTEMS}
    focus = results["WT"]
    focus = focus[focus["is_focus_hbond"] | focus["is_focus_hydrophobic"]].sort_values("resid_native")
    labels = [f"{row.resname}{row.resid_native}" for row in focus.itertuples()]
    x = np.arange(len(focus))
    width = 0.8 / len(SYSTEMS)

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.1), 5.5))
    for i, system in enumerate(SYSTEMS):
        df = results[system].set_index("resid_native").loc[focus["resid_native"]]
        offset = (i - (len(SYSTEMS) - 1) / 2) * width
        ax.bar(x + offset, df["rmsf_mean_A"], width=width, yerr=df["rmsf_sd_A"],
               color=SYSTEM_COLORS[system], label=system, capsize=2,
               edgecolor="k", linewidth=0.3)
        for resid, row in zip(focus["resid_native"], df.itertuples()):
            rows.append({"variant": variant, "system": system, "metric": "rmsf_ca_A",
                         "resid_native": resid, "mean": row.rmsf_mean_A, "sd": row.rmsf_sd_A})

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Cα RMSF (Å)")
    ax.set_title(f"Replicate-mean pocket-residue Cα RMSF ({variant}, n=4 reps/system, error bars = SD)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="System")

    fig.tight_layout()
    path = os.path.join(out_dir, f"apo_rmsf_comparison_{variant}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rmsd_rows, rmsf_rows = [], []
    for variant in VARIANTS:
        plot_rmsd_comparison(args.metrics_dir, variant, args.out_dir, rmsd_rows)
        plot_rmsf_comparison(args.metrics_dir, variant, args.out_dir, rmsf_rows)

    rmsd_path = os.path.join(args.out_dir, "apo_rmsd_replica_mean.csv")
    pd.DataFrame(rmsd_rows).to_csv(rmsd_path, index=False)
    print(f"Saved: {rmsd_path}")

    rmsf_path = os.path.join(args.out_dir, "apo_rmsf_replica_mean.csv")
    pd.DataFrame(rmsf_rows).to_csv(rmsf_path, index=False)
    print(f"Saved: {rmsf_path}")


if __name__ == "__main__":
    main()
