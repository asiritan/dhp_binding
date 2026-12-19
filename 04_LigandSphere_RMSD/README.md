# 04 — Ligand-Sphere RMSD

**Stage in the project:** `1_MVP-PreDock/*/1_LigandSphere/<Ligand>` — RMSD analysis local to the ligand binding pocket ("two-sphere": pocket + allosteric spheres around the ligand), plus per-residue relabeling/replotting and pooled Relaxed-vs-Nonrelaxed statistics.

## What's here

| Script | Usage |
|---|---|
| `rmsd_two_sphere2.py` | Core two-sphere RMSD analysis. Computes Global/Pocket/Allosteric RMSD (backbone-only and all-atom) across models, with per-residue and per-atom breakdowns. |
| `residue_rmsd_relabel.py` | Re-plots the per-residue RMSD line plots from an existing `residue_lists_two_sphere.csv` (output of `rmsd_two_sphere2.py`) **without re-running alignment** — adds one-letter residue codes on the x-axis and approximate domain annotation bars. Complements, does not replace, `rmsd_two_sphere2.py`'s own plots. |
| `combined_violin.py` | Pools `rmsd_summary_two_sphere.csv` from a Relaxed run and a Nonrelaxed run into one split-violin plot comparing Global/Pocket/Allosteric RMSD distributions between the two groups. |
| `combined_anova.py` | Two-way ANOVA (Group × Mutant) on the same pooled Relaxed+Nonrelaxed summary CSV, per RMSD type, with normality/variance diagnostics and a plain-language summary log. Falls back to an additive model when the interaction term isn't estimable (needs ≥2 replicates per cell). |
| `label_cleaner.py` | Shared filename-normalization helper (same utility as in [`../02_GlobalRMSD_Matrix`](../02_GlobalRMSD_Matrix) and [`../03_ResidueRMSD_Matrix`](../03_ResidueRMSD_Matrix)). |

## Usage

```bash
# 1. Run the core two-sphere RMSD analysis (per Relaxed/Nonrelaxed run)
python3 rmsd_two_sphere2.py --dir . --out_csv rmsd_summary_two_sphere.csv

# 2. Optional: re-plot per-residue RMSD with amino-acid labels + domain bars
python3 residue_rmsd_relabel.py --csv residue_lists_two_sphere.csv

# 3. Pool Relaxed + Nonrelaxed results for group comparison
python3 combined_violin.py --relaxed Relaxed/rmsd_summary_two_sphere.csv --nonrelaxed Nonrelaxed/rmsd_summary_two_sphere.csv
python3 combined_anova.py  --relaxed Relaxed/rmsd_summary_two_sphere.csv --nonrelaxed Nonrelaxed/rmsd_summary_two_sphere.csv --out_dir .
```

Run `--help` on any script for the exact flags — several outputs from step 1 (`rmsd_summary_two_sphere.csv`, `residue_lists_two_sphere.csv`) feed directly into steps 2–3.

## Dependencies

Python 3, `numpy`, `matplotlib`, `biopython`; `combined_anova.py` additionally needs `scipy` (Shapiro-Wilk, Levene) and likely `statsmodels` for the ANOVA.

## Note

This is the canonical copy. Identical working copies exist per ligand/relaxation-state under `1_MVP-PreDock/*/1_LigandSphere/<Ligand>/{Nonrelaxed,Relaxed,Combined}/` — those are untouched.
