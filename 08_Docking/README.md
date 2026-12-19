# 08 — Docking (AutoDock Vina)

**Stage in the project:** `3_Docking/` — docks benidipine into each validated receptor model with AutoDock Vina, in both cation and neutral protonation states, then collects and plots the resulting scores.

These are generic pipeline scripts (receptor/ligand names and type are passed as arguments, not hardcoded), copied from a broader multi-ligand AutoDock Vina working directory. Only [`../../3_Docking`](../../3_Docking) holds this project's actual (benidipine-only) data — see its README for what was kept vs. dropped.

## Pipeline order

| Step | Script | Usage |
|---|---|---|
| 1 | `1_prepare_receptor.sh` | `./1_prepare_receptor.sh <receptor> <ligand_type>` — prepares a receptor's PDB for docking (adds charges/types, writes `.pdbqt`), logging to `results/<receptor>/<ligand_type>/logs/`. |
| 2 | `2_prepare_ligand_sdf.sh` | `./2_prepare_ligand_sdf.sh <receptor> neutral` — converts a neutral-form ligand `.sdf` to a Vina-ready `.pdbqt` via `mk_prepare_ligand.py`. |
| 2.5 | `2.5_prepare_ligand_mol2_neutral.sh` / `2.5_prepare_ligand_mol2_cation.sh` | Same, but from a `.mol2` file — used when the ligand needs to be read from a pre-protonated/charged mol2 (the `_cation` variant expects filenames like `<receptor>_cat.mol2` and writes `<receptor>_ligand_cat.pdbqt`). |
| 3 | `3_run_vina.sh` | `./3_run_vina.sh <receptor> <ligand_type>` — runs AutoDock Vina for every receptor `.pdbqt` under `receptors/<receptor>/` against the matching ligand, logging to `results/<receptor>/<ligand_type>/logs/`. |
| 4 | `4_export_results.sh` | `./4_export_results.sh <receptor> <ligand_type>` — exports/collects the Vina output poses and scores from the run in step 3. |
| 5 | `parse_vina_scores.sh` | Parses exported Vina logs into a scores table — **edit the `RECEPTOR`/`LIGAND_TYPE` variables at the top before running.** |
| — | `automate.sh` | Convenience wrapper that runs steps 1–4 back-to-back for one receptor/ligand-type combination — **edit the variables at the top (`RECEPTOR`, `LIGAND_TYPE`, `SKIP_RECEPTOR_PREP`) before running.** |
| — | `rename_receptors.py` | Utility: renames AlphaFold/relaxation-pipeline PDB files to the standardized `{MUTATION}_R_{R#}.pdb` / `{MUTATION}_NR_{R#}.pdb` format expected by the steps above. |

## Plotting / stats (run after step 4/5)

| Script | Usage |
|---|---|
| `plot_scores.py` | Basic bar/summary plot of docking scores for one receptor/ligand-type run. |
| `plot_best_scores_SI.py` | Best-pose score summary figure formatted for the supplementary information. |
| `plot_scatter.py` / `plot_scatter_YBG.py` | Scatter plots of docking score vs. a second metric (e.g. pose RMSD); `_YBG` is a yellow-blue-green color variant. |
| `plot_violin.py` / `plot_violin_SI.py` | Violin plots of score distributions across models; `_SI` is formatted for the supplementary information. |
| `plot_violin_anova.py` | Violin plot annotated with ANOVA/Tukey pairwise significance. |
| `plot_cation_v_neutral.py` | Compares docking scores between the cation and neutral protonation states of the same ligand. |

## Usage

```bash
# One receptor/ligand-type combination, step by step
./1_prepare_receptor.sh benidipine cation
./2.5_prepare_ligand_mol2_cation.sh benidipine cation
./3_run_vina.sh benidipine cation
./4_export_results.sh benidipine cation
./parse_vina_scores.sh    # edit RECEPTOR/LIGAND_TYPE inside first

# Or, edit the variables at the top of automate.sh and run all of the above in one go
./automate.sh
```

Run from a working directory laid out like `3_Docking/` (`receptors/<name>/`, `ligands/<cation|neutral>/`, `results/<name>/<ligand_type>/`).

## Dependencies

AutoDock Vina (`vina`), the Meeko `mk_prepare_ligand.py` / receptor-prep tooling, Python 3 with `pandas` and `matplotlib` (plotting scripts), `scipy`/`statsmodels` for `plot_violin_anova.py`.
