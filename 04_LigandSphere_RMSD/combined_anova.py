#!/usr/bin/env python3
"""
combined_anova.py

Two-way ANOVA (Group x Mutant) on the pooled Relaxed + Nonrelaxed
rmsd_summary_two_sphere.csv, run separately for Global/Pocket/Allosteric
RMSD. Group x Mutant interaction is only estimable when every cell has >=2
replicates (i.e. >=2 ranks per mutant); otherwise falls back to the additive
model (Group + Mutant, no interaction) and says so in the summary log.

Outputs (written to --out_dir):
  anova_results.csv      one row per (RMSD_Type, Term): df, sum_sq, F, p, partial_eta_sq
  anova_diagnostics.csv  Shapiro-Wilk (normality) + Levene (equal variance) per RMSD_Type
  anova_summary.log      plain-language summary of the above, for a human to read
"""

import os
import re
import sys
import argparse
import datetime
from pathlib import Path


def _ligand_log_path(cwd="."):
    """Resolve the per-ligand log file: <LigandDir>/<LigandDir>.log.
    If cwd is a Relaxed/Nonrelaxed/Combined subdirectory, log to the ligand
    root above it so all stages touching one ligand accumulate in one file.
    """
    d = Path(cwd).resolve()
    if d.name in ("Relaxed", "Nonrelaxed", "Combined"):
        ligand_dir = d.parent
    else:
        ligand_dir = d
    return ligand_dir / f"{ligand_dir.name}.log"


def _append_log(cwd, script, command, inputs, outputs, notes=None):
    path = _ligand_log_path(cwd)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as fh:
        fh.write(f"\n{'-'*70}\n[{ts}] {script}\n")
        fh.write(f"Directory : {Path(cwd).resolve()}\n")
        fh.write(f"Command   : {command}\n")
        if notes:
            fh.write(f"Notes     : {notes}\n")
        fh.write(f"Inputs ({len(inputs)}):\n")
        for i in inputs:
            fh.write(f"  - {i}\n")
        fh.write(f"Outputs ({len(outputs)}):\n")
        for o in outputs:
            fh.write(f"  - {o}\n")
        fh.write(f"{'-'*70}\n")


def _mutant_of(model_name):
    """Strip a Model filename down to the bare mutant id (no rank, no seed,
    no rel_/relaxed markers), e.g. 'rel_E1135K_R1_S23.pdb' and
    'E1135K_R1.pdb' both -> 'E1135K'.
    """
    stem = model_name[:-4] if model_name.lower().endswith(".pdb") else model_name
    if stem.startswith("rel_"):
        stem = stem[len("rel_"):]
    stem = re.sub(r"_S\d+$", "", stem)   # trailing seed
    stem = re.sub(r"_R\d+$", "", stem)   # trailing rank
    return stem


def main():
    ap = argparse.ArgumentParser(description="Two-way ANOVA (Group x Mutant) on combined Relaxed/Nonrelaxed RMSD")
    ap.add_argument("--relaxed_dir", required=True, help="Relaxed run directory (contains rmsd_summary_two_sphere.csv)")
    ap.add_argument("--nonrelaxed_dir", required=True, help="Nonrelaxed run directory (contains rmsd_summary_two_sphere.csv)")
    ap.add_argument("--out_dir", default=".", help="Directory to write outputs into")
    ap.add_argument("--alpha", type=float, default=0.05, help="Significance threshold for the summary log")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    relaxed_csv = Path(args.relaxed_dir) / "rmsd_summary_two_sphere.csv"
    nonrelaxed_csv = Path(args.nonrelaxed_dir) / "rmsd_summary_two_sphere.csv"

    df_relaxed = pd.read_csv(relaxed_csv)
    df_relaxed["Group"] = "Relaxed"
    df_nonrelaxed = pd.read_csv(nonrelaxed_csv)
    df_nonrelaxed["Group"] = "Nonrelaxed"

    df_rmsd = pd.concat([df_relaxed, df_nonrelaxed], ignore_index=True)
    # Exclude each group's reference/template structure (RMSD-to-self is
    # always 0 and isn't a real observation of the Group x Mutant design).
    df_rmsd = df_rmsd[df_rmsd["Model"] != df_rmsd["Reference"]].copy()
    df_rmsd["Mutant"] = df_rmsd["Model"].apply(_mutant_of)

    global_col = next(c for c in df_rmsd.columns if c.lower() == "global_rmsd")
    pocket_col = next(c for c in df_rmsd.columns if "pocket" in c.lower())
    allosteric_col = next(c for c in df_rmsd.columns if "allosteric" in c.lower())
    rmsd_types = [global_col, pocket_col, allosteric_col]

    # Can we estimate the Group x Mutant interaction? Only if every cell has
    # >=2 replicates (i.e. >=2 ranks per mutant per group). With 1 replicate
    # per cell the full model is saturated (zero residual df), so fall back
    # to the additive model instead of silently producing garbage p-values.
    cell_counts = df_rmsd.groupby(["Group", "Mutant"]).size()
    can_fit_interaction = cell_counts.min() >= 2
    formula_term = "C(Group) * C(Mutant)" if can_fit_interaction else "C(Group) + C(Mutant)"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_rows = []
    diagnostics_rows = []
    summary_lines = []
    summary_lines.append("Two-way ANOVA: RMSD ~ Group * Mutant" if can_fit_interaction
                          else "Two-way ANOVA (additive only -- see note below): RMSD ~ Group + Mutant")
    summary_lines.append(f"Relaxed dir    : {Path(args.relaxed_dir).resolve()}")
    summary_lines.append(f"Nonrelaxed dir : {Path(args.nonrelaxed_dir).resolve()}")
    summary_lines.append(f"Mutants        : {sorted(df_rmsd['Mutant'].unique())}")
    summary_lines.append(f"Replicates/cell: min={cell_counts.min()}, max={cell_counts.max()}")
    if not can_fit_interaction:
        summary_lines.append(
            "NOTE: at least one Group x Mutant cell has only 1 replicate, so the "
            "interaction term is not estimable (would leave 0 residual df). "
            "Dropped the interaction term and fit the additive model instead."
        )
    summary_lines.append("")

    for rmsd_type in rmsd_types:
        sub = df_rmsd[["Group", "Mutant", rmsd_type]].dropna().rename(columns={rmsd_type: "RMSD"})

        model = ols(f"RMSD ~ {formula_term}", data=sub).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)

        ss_resid = anova_table.loc["Residual", "sum_sq"]
        for term in anova_table.index:
            row = anova_table.loc[term]
            partial_eta_sq = (row["sum_sq"] / (row["sum_sq"] + ss_resid)) if term != "Residual" else float("nan")
            results_rows.append({
                "RMSD_Type": rmsd_type,
                "Term": term,
                "df": row["df"],
                "sum_sq": row["sum_sq"],
                "F": row.get("F", float("nan")),
                "p_value": row.get("PR(>F)", float("nan")),
                "partial_eta_sq": partial_eta_sq,
            })

        # Diagnostics: are the ANOVA assumptions plausible here?
        shapiro_stat, shapiro_p = stats.shapiro(model.resid)

        groups_for_levene = [g["RMSD"].to_numpy() for _, g in sub.groupby(["Group", "Mutant"], observed=True)]
        # Levene's test needs >=2 observations in every cell to compute a
        # within-cell deviation; with 1 replicate/cell it's not computable
        # (scipy returns NaN), which is different from "assumption violated".
        levene_computable = min(len(g) for g in groups_for_levene) >= 2
        if levene_computable:
            levene_stat, levene_p = stats.levene(*groups_for_levene)
        else:
            levene_stat, levene_p = float("nan"), float("nan")
        diagnostics_rows.append({"RMSD_Type": rmsd_type, "Test": "Shapiro-Wilk (residual normality)", "Statistic": shapiro_stat, "p_value": shapiro_p})
        diagnostics_rows.append({"RMSD_Type": rmsd_type, "Test": "Levene (equal variance across cells)", "Statistic": levene_stat, "p_value": levene_p})

        # Plain-language summary for this RMSD type
        summary_lines.append(f"--- {rmsd_type} ---")
        for term in anova_table.index:
            if term == "Residual":
                continue
            p = anova_table.loc[term, "PR(>F)"]
            f_val = anova_table.loc[term, "F"]
            sig = "SIGNIFICANT" if p < args.alpha else "not significant"
            summary_lines.append(f"  {term}: F={f_val:.3f}, p={p:.4f} ({sig} at alpha={args.alpha})")
        norm_flag = "OK" if shapiro_p >= args.alpha else "VIOLATED"
        if levene_computable:
            var_flag = "OK" if levene_p >= args.alpha else "VIOLATED"
            var_str = f"{var_flag} (Levene p={levene_p:.4f})"
        else:
            var_str = "N/A -- needs >=2 replicates/cell to compute"
        summary_lines.append(f"  Diagnostics: normality {norm_flag} (Shapiro p={shapiro_p:.4f}), equal variance {var_str}")
        summary_lines.append("")

    results_df = pd.DataFrame(results_rows)
    out_results = out_dir / "anova_results.csv"
    results_df.to_csv(out_results, index=False, float_format="%.6g")

    diagnostics_df = pd.DataFrame(diagnostics_rows)
    out_diagnostics = out_dir / "anova_diagnostics.csv"
    diagnostics_df.to_csv(out_diagnostics, index=False, float_format="%.6g")

    out_summary = out_dir / "anova_summary.log"
    with open(out_summary, "w") as fh:
        fh.write("\n".join(summary_lines) + "\n")

    print(f"Saved ANOVA results     -> {out_results}")
    print(f"Saved ANOVA diagnostics -> {out_diagnostics}")
    print(f"Saved ANOVA summary log -> {out_summary}")

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=str(out_dir),
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[str(relaxed_csv), str(nonrelaxed_csv)],
        outputs=[str(out_results), str(out_diagnostics), str(out_summary)],
        notes=f"mutants={sorted(df_rmsd['Mutant'].unique())}; interaction_fit={can_fit_interaction}",
    )


if __name__ == "__main__":
    main()
