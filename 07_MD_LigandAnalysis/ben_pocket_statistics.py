#!/usr/bin/env python3
"""
ben_pocket_statistics.py -- Welch's t-test (unequal variance), run on REPLICA-MEAN
values (n=4 per group), comparing WT vs each mutant (E1135K, G402S, I1186T, Q1060M,
8FD7) on three BEN-side metrics, from the already-exported
ben_rmsd_rmsf_capped120_aligned CSVs (export_rmsd_rmsf.py, post-alignment-fix):
  - pocket-residue CA RMSF (rmsf_pocket.csv)
  - ligand backbone RMSD, collapsed to one per-replica mean (rmsd.csv)
  - benidipine functional-group RMSF, collapsed to one per-replica mean per
    LIGAND_GROUPS region (rmsf_ligand.csv, grouped via ben_replicate_comparison's
    ATOM_TO_GROUP mapping)

Each replica's own frame-by-frame time series is first collapsed to ONE mean value
per residue/group before testing -- frames within a replica are highly
autocorrelated (not independent draws), so testing at the frame level would
drastically inflate the apparent sample size and false-positive rate.

8FD7 uses different native residue numbering (CLAUDE.md: offset -20) -- pocket-RMSF
focus residues are aligned by POSITION within the hbond/hydrophobic groups (same
convention as ben_replicate_comparison.py's focus_ordered()), not by raw resid, with
WT's own resid/resname kept as the human-readable label for each position.

Benjamini-Hochberg FDR correction is applied across everything tested WITHIN each
individual WT-vs-mutant comparison (pocket RMSF: across focus residues; ligand RMSD:
single value, no correction needed; functional-group RMSF: across the 6 groups).

Usage:
    python3 ben_pocket_statistics.py --metrics-dir ben_rmsd_rmsf_capped120_aligned \\
        --out-dir ben_statistics
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ben_replicate_comparison import SYSTEMS, ATOM_TO_GROUP, LIGAND_GROUP_ORDER

N_REPS = 4


def load_reps(metrics_dir, system, kind):
    dfs = []
    for rep in range(N_REPS):
        prefix = f"{system}_BEN_rep{rep}"
        path = os.path.join(metrics_dir, prefix, f"{kind}.csv")
        dfs.append(pd.read_csv(path))
    return dfs


def focus_ordered(df):
    hbond = df[df["is_focus_hbond"]].sort_values("resid")
    hydrophobic = df[df["is_focus_hydrophobic"]].sort_values("resid")
    return pd.concat([hbond, hydrophobic], ignore_index=True)


def pocket_rmsf_table(metrics_dir, system):
    """position (0..n-1, aligned across systems incl. 8FD7's different numbering)
    -> one column per replica mean RMSF."""
    dfs = load_reps(metrics_dir, system, "rmsf_pocket")
    ordered = [focus_ordered(d) for d in dfs]
    n = len(ordered[0])
    cols = {f"{system}_BEN_rep{i}": ordered[i]["rmsf_ca_A"].values[:n] for i in range(N_REPS)}
    table = pd.DataFrame(cols, index=range(n))
    return table, ordered[0][["resid", "resname"]].reset_index(drop=True)


def ligand_rmsd_table(metrics_dir, system):
    """single-row table: one column per replica MEAN-OVER-FRAMES ligand RMSD."""
    dfs = load_reps(metrics_dir, system, "rmsd")
    cols = {f"{system}_BEN_rep{i}": [dfs[i]["rmsd_ligand_A"].mean()] for i in range(N_REPS)}
    return pd.DataFrame(cols, index=[0])


def functional_group_table(metrics_dir, system):
    """group (LIGAND_GROUP_ORDER) -> one column per replica mean RMSF within that
    region (mean over the region's atoms, for that one replica)."""
    dfs = load_reps(metrics_dir, system, "rmsf_ligand")
    cols = {}
    for i, d in enumerate(dfs):
        d = d.copy()
        d["group"] = d["atom_name"].map(ATOM_TO_GROUP)
        cols[f"{system}_BEN_rep{i}"] = d.groupby("group")["rmsf_A"].mean().reindex(LIGAND_GROUP_ORDER)
    return pd.DataFrame(cols)


def welch_rows(table_a, table_b, label_df=None, label_cols=None):
    """table_a/table_b: index (position/group) x replica columns, same index.
    diff = mean_a - mean_b (mutant - WT)."""
    out = []
    for idx in table_a.index:
        a = table_a.loc[idx].to_numpy(dtype=float)
        b = table_b.loc[idx].to_numpy(dtype=float)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) < 2 or len(b) < 2:
            continue
        t, p = stats.ttest_ind(a, b, equal_var=False)
        row = {"index": idx}
        if label_df is not None:
            row.update(label_df.loc[idx].to_dict())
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

    wt_rmsf, wt_labels = pocket_rmsf_table(args.metrics_dir, "WT")
    wt_rmsd = ligand_rmsd_table(args.metrics_dir, "WT")
    wt_group = functional_group_table(args.metrics_dir, "WT")

    rmsf_rows, rmsd_rows, group_rows = [], [], []
    for mutant in [s for s in SYSTEMS if s != "WT"]:
        mut_rmsf, _ = pocket_rmsf_table(args.metrics_dir, mutant)
        r = welch_rows(mut_rmsf, wt_rmsf, label_df=wt_labels)
        r.insert(0, "comparison", f"{mutant}_vs_WT")
        rmsf_rows.append(r)

        mut_rmsd = ligand_rmsd_table(args.metrics_dir, mutant)
        rd = welch_rows(mut_rmsd, wt_rmsd)
        rd.insert(0, "comparison", f"{mutant}_vs_WT")
        rmsd_rows.append(rd)

        mut_group = functional_group_table(args.metrics_dir, mutant)
        g = welch_rows(mut_group, wt_group)
        g.insert(0, "comparison", f"{mutant}_vs_WT")
        g = g.rename(columns={"index": "functional_group"})
        group_rows.append(g)

    rmsf_out = pd.concat(rmsf_rows, ignore_index=True).drop(columns=["index"])
    rmsd_out = pd.concat(rmsd_rows, ignore_index=True).drop(columns=["index"])
    group_out = pd.concat(group_rows, ignore_index=True)

    # Ligand RMSD is one value per replica (no within-comparison multiple testing to
    # correct for) -- apply FDR across the 5 WT-vs-mutant comparisons instead, since
    # together they are the family of tests being screened.
    if len(rmsd_out):
        rmsd_out["p_fdr"] = multipletests(rmsd_out["p_raw"], method="fdr_bh")[1]
        rmsd_out["significant_fdr05"] = rmsd_out["p_fdr"] < 0.05

    rmsf_path = os.path.join(args.out_dir, "ben_pocket_rmsf_statistics.csv")
    rmsd_path = os.path.join(args.out_dir, "ben_ligand_rmsd_statistics.csv")
    group_path = os.path.join(args.out_dir, "ben_ligand_group_rmsf_statistics.csv")
    rmsf_out.to_csv(rmsf_path, index=False)
    rmsd_out.to_csv(rmsd_path, index=False)
    group_out.to_csv(group_path, index=False)

    print(f"Wrote {rmsf_path} ({len(rmsf_out)} rows, "
          f"{int(rmsf_out['significant_fdr05'].sum())} significant at FDR<0.05)")
    print(f"Wrote {rmsd_path} ({len(rmsd_out)} rows, "
          f"{int(rmsd_out['significant_fdr05'].sum())} significant at FDR<0.05)")
    print(f"Wrote {group_path} ({len(group_out)} rows, "
          f"{int(group_out['significant_fdr05'].sum())} significant at FDR<0.05)")


if __name__ == "__main__":
    main()
