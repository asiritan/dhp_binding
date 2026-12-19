#!/usr/bin/env python3
"""
apo_pocket_statistics.py -- Welch's t-test (unequal variance), run on REPLICA-MEAN
values (n=4 per group), on pocket-residue CA RMSF and pocket pairwise min-heavy-atom
distances, from the already-exported apo_metrics_capped115 CSVs
(apo_trajectory_metrics.py). Comparisons:
  - WT vs each mutant, within each variant (NR_R1, R1_R) separately
  - NR_R1 vs R1_R (relaxed vs nonrelaxed), within each system (WT + 4 mutants)

Each replica's own frame-by-frame time series is first collapsed to ONE mean value
per residue/pair before testing -- frames within a replica are highly autocorrelated
(not independent draws), so testing at the frame level would drastically inflate the
apparent sample size and false-positive rate. The replica mean (n=4 per group) is the
correct, if underpowered, unit of analysis here.

Benjamini-Hochberg FDR correction is applied across all residues/pairs tested WITHIN
each individual comparison (not pooled across different comparisons), since each
comparison answers a separate question.

Usage:
    python3 apo_pocket_statistics.py --metrics-dir apo_metrics_capped115 \\
        --out-dir apo_statistics
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SYSTEMS = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
VARIANTS = ["NR_R1", "R1_R"]


def replica_dirs(metrics_dir, system, variant):
    pattern = os.path.join(metrics_dir, f"{system}_{variant}_rep*")
    return sorted(glob.glob(pattern))


def load_rmsf_replica_means(metrics_dir, system, variant):
    """resid_native (focus residues only) -> one column per replica mean RMSF."""
    cols = {}
    for d in replica_dirs(metrics_dir, system, variant):
        prefix = os.path.basename(d)
        df = pd.read_csv(os.path.join(d, f"{prefix}_rmsf.csv"))
        df = df[(df["is_focus_hbond"]) | (df["is_focus_hydrophobic"])]
        cols[prefix] = df.set_index("resid_native")["rmsf_ca_A"]
    return pd.DataFrame(cols)


def load_distance_replica_means(metrics_dir, system, variant):
    """(resid_a_native, resid_b_native) -> one column per replica MEAN-OVER-FRAMES
    distance (collapsing the per-frame time series to a single replica-level value)."""
    cols = {}
    for d in replica_dirs(metrics_dir, system, variant):
        prefix = os.path.basename(d)
        df = pd.read_csv(os.path.join(d, f"{prefix}_pocket_distances.csv"))
        cols[prefix] = df.groupby(["resid_a_native", "resid_b_native"])["distance_A"].mean()
    return pd.DataFrame(cols)


def welch_rows(table_a, table_b, index_names):
    """table_a/table_b: index (residue or pair) x replica columns. diff = mean_a - mean_b."""
    common = table_a.index.intersection(table_b.index)
    out = []
    for idx in common:
        a = table_a.loc[idx].to_numpy(dtype=float)
        b = table_b.loc[idx].to_numpy(dtype=float)
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if len(a) < 2 or len(b) < 2:
            continue
        t, p = stats.ttest_ind(a, b, equal_var=False)
        key = idx if isinstance(idx, tuple) else (idx,)
        row = dict(zip(index_names, key))
        row.update(mean_a=a.mean(), mean_b=b.mean(), diff=a.mean() - b.mean(),
                    sd_a=a.std(ddof=1), sd_b=b.std(ddof=1), t_stat=t, p_raw=p,
                    n_a=len(a), n_b=len(b))
        out.append(row)
    df = pd.DataFrame(out)
    if len(df):
        df["p_fdr"] = multipletests(df["p_raw"], method="fdr_bh")[1]
        df["significant_fdr05"] = df["p_fdr"] < 0.05
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rmsf_rows, dist_rows = [], []

    for variant in VARIANTS:
        wt_rmsf = load_rmsf_replica_means(args.metrics_dir, "WT", variant)
        wt_dist = load_distance_replica_means(args.metrics_dir, "WT", variant)
        for mutant in SYSTEMS[1:]:
            mut_rmsf = load_rmsf_replica_means(args.metrics_dir, mutant, variant)
            mut_dist = load_distance_replica_means(args.metrics_dir, mutant, variant)

            r = welch_rows(mut_rmsf, wt_rmsf, ["resid_native"])
            r.insert(0, "comparison", f"{mutant}_vs_WT")
            r.insert(1, "variant", variant)
            rmsf_rows.append(r)

            d = welch_rows(mut_dist, wt_dist, ["resid_a_native", "resid_b_native"])
            d.insert(0, "comparison", f"{mutant}_vs_WT")
            d.insert(1, "variant", variant)
            dist_rows.append(d)

    for system in SYSTEMS:
        nr_rmsf = load_rmsf_replica_means(args.metrics_dir, system, "NR_R1")
        r1_rmsf = load_rmsf_replica_means(args.metrics_dir, system, "R1_R")
        nr_dist = load_distance_replica_means(args.metrics_dir, system, "NR_R1")
        r1_dist = load_distance_replica_means(args.metrics_dir, system, "R1_R")

        r = welch_rows(nr_rmsf, r1_rmsf, ["resid_native"])
        r.insert(0, "comparison", f"{system}_NR_R1_vs_R1_R")
        r.insert(1, "variant", "relaxed_vs_nonrelaxed")
        rmsf_rows.append(r)

        d = welch_rows(nr_dist, r1_dist, ["resid_a_native", "resid_b_native"])
        d.insert(0, "comparison", f"{system}_NR_R1_vs_R1_R")
        d.insert(1, "variant", "relaxed_vs_nonrelaxed")
        dist_rows.append(d)

    rmsf_out = pd.concat(rmsf_rows, ignore_index=True)
    dist_out = pd.concat(dist_rows, ignore_index=True)

    rmsf_path = os.path.join(args.out_dir, "apo_rmsf_statistics.csv")
    dist_path = os.path.join(args.out_dir, "apo_pocket_distance_statistics.csv")
    rmsf_out.to_csv(rmsf_path, index=False)
    dist_out.to_csv(dist_path, index=False)

    print(f"Wrote {rmsf_path} ({len(rmsf_out)} rows, "
          f"{int(rmsf_out['significant_fdr05'].sum())} significant at FDR<0.05)")
    print(f"Wrote {dist_path} ({len(dist_out)} rows, "
          f"{int(dist_out['significant_fdr05'].sum())} significant at FDR<0.05)")


if __name__ == "__main__":
    main()
