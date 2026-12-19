#!/usr/bin/env python3
"""
ben_interaction_statistics.py -- Welch's t-test (unequal variance), run on
REPLICA-MEAN values (n=4 per group), comparing WT vs each mutant (E1135K,
G402S, I1186T, Q1060M, 8FD7) on interaction-type frequency (% of frames) per
residue, from export_contact_summary.py's per-replica CSV output
(<prefix>_interaction_summary.csv), the same data plot_interaction_summary_
comparison.py plots.

Mirrors ben_pocket_statistics.py's convention exactly: each replica's own
frame-by-frame interaction trace is already collapsed to one % value per
(system, replica, interaction, resid) by export_contact_summary.py, so no
further within-replica averaging is needed here -- the 4 replica values ARE
the n=4 sample per group.

8FD7 uses different native residue numbering -- remapped to the native-
numbering equivalent via REMAP_8FD7_TO_NATIVE (same mapping used by
plot_interaction_summary_comparison.py and plot_contact_frequency_bars.py)
before testing, so WT-vs-8FD7 comparisons line up on the same resid; a
residue with no mapping is dropped from that comparison only.

Benjamini-Hochberg FDR correction is applied across all (interaction, resid)
pairs tested WITHIN each individual WT-vs-mutant comparison (that
comparison's own family of tests), same scope convention as
ben_pocket_statistics.py's pocket-RMSF correction.

Usage:
    python3 ben_interaction_statistics.py --summary-dir ben_contact_summary_capped120 \\
        --out interaction_summary_comparison/interaction_summary_statistics.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from plot_occupancy_bars import REMAP_8FD7_TO_NATIVE

SYSTEM_ORDER = ["WT_BEN", "E1135K_BEN", "G402S_BEN", "I1186T_BEN", "Q1060M_BEN", "8FD7_BEN"]


def load_interaction_summary(summary_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(summary_dir, "**", "*_interaction_summary.csv"), recursive=True)):
        rows.append(pd.read_csv(csv))
    df = pd.concat(rows, ignore_index=True)

    is_8fd7 = df["system"] == "8FD7_BEN"
    mapped = df.loc[is_8fd7, "resid"].map(REMAP_8FD7_TO_NATIVE)
    df = df[~(is_8fd7 & mapped.isna())].copy()
    df.loc[df["system"] == "8FD7_BEN", "resid"] = df.loc[df["system"] == "8FD7_BEN", "resid"].map(
        REMAP_8FD7_TO_NATIVE)
    return df


def rep_values(df, system, interaction, resid):
    sub = df[(df["system"] == system) & (df["interaction"] == interaction) & (df["resid"] == resid)]
    return sub["pct_frames"].to_numpy(dtype=float)


def welch_rows(df, mutant, resname_lookup):
    """One row per (interaction, resid) that has >=2 replicate values in
    BOTH WT and this mutant. Residues with zero activity in both groups are
    still included (Welch's t-test on two all-zero/near-zero arrays is well
    defined and reports no difference), matching ben_pocket_statistics.py's
    choice not to pre-filter on activity."""
    pairs = df[["interaction", "resid"]].drop_duplicates().itertuples(index=False)
    out = []
    for interaction, resid in pairs:
        a = rep_values(df, mutant, interaction, resid)
        b = rep_values(df, "WT_BEN", interaction, resid)
        if len(a) < 2 or len(b) < 2:
            continue
        if a.std(ddof=1) == 0 and b.std(ddof=1) == 0:
            # Both groups are a constant (e.g. Salt bridge: 0% in every replica of
            # every system at this residue) -- Welch's t-stat is 0/0 (NaN), and a
            # single NaN p-value poisons multipletests() for the whole comparison's
            # FDR correction, not just this row. Nothing to test; skip, don't report.
            continue
        t, p = stats.ttest_ind(a, b, equal_var=False)
        out.append({
            "comparison": f"{mutant.replace('_BEN', '')}_vs_WT",
            "interaction": interaction,
            "resid": resid,
            "resname": resname_lookup.get(resid, "?"),
            "mean_mutant": a.mean(), "mean_wt": b.mean(), "diff": a.mean() - b.mean(),
            "sd_mutant": a.std(ddof=1), "sd_wt": b.std(ddof=1),
            "t_stat": t, "p_raw": p, "n_mutant": len(a), "n_wt": len(b),
        })
    out_df = pd.DataFrame(out)
    if len(out_df):
        out_df["p_fdr"] = multipletests(out_df["p_raw"], method="fdr_bh")[1]
        out_df["significant_fdr05"] = out_df["p_fdr"] < 0.05
    return out_df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    df = load_interaction_summary(args.summary_dir)
    resname_lookup = df.drop_duplicates("resid").set_index("resid")["resname"].to_dict()

    rows = []
    for mutant in [s for s in SYSTEM_ORDER if s != "WT_BEN"]:
        rows.append(welch_rows(df, mutant, resname_lookup))

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out_df)} rows, "
          f"{int(out_df['significant_fdr05'].sum())} significant at FDR<0.05)")


if __name__ == "__main__":
    main()
