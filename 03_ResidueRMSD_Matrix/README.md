# 03 — Residue RMSD Matrix

**Stage in the project:** `1_MVP-PreDock/*/3_ResidueMatrix` — pairwise RMSD restricted to a curated residue selection (rather than the whole structure), at CA/backbone/sidechain resolution via one unified script.

## What's here

| Script | Usage |
|---|---|
| `residue_list_rmsd_matrix.py` | Unified RMSD matrix script over a hardcoded residue selection — **edit `residue_selection` in the script before running.** Mode is chosen via `--mode`. |
| `rmsd_matrix_panel.py` | Backbone \| Sidechain two-panel heatmap with one shared color scale and one colorbar, built from the `--mode backbone` and `--mode sidechain` CSVs (same script as in [`../02_GlobalRMSD_Matrix`](../02_GlobalRMSD_Matrix)). Pass every CSV that should share the scale with `--scale_csv`. |
| `label_cleaner.py` | Shared helper: normalizes AlphaFold-style filenames into short labels (same utility as in [`../02_GlobalRMSD_Matrix`](../02_GlobalRMSD_Matrix)). |

## Usage

```bash
# CA RMSD
python3 residue_list_rmsd_matrix.py --mode ca --out_csv ca.csv --out_png ca.png

# Backbone RMSD
python3 residue_list_rmsd_matrix.py --mode backbone --out_csv bb.csv --out_png bb.png

# Sidechain RMSD
python3 residue_list_rmsd_matrix.py --mode sidechain --out_csv sc.csv --out_png sc.png
```

All three modes use the same blue→red (`coolwarm`) colormap; tick labels drop `rel_` and a trailing `_R1`, and combined Relaxed+Nonrelaxed matrices get quadrant lines and group labels.

**Before running:** open the script and edit the `residue_selection` list to match the residues you want to restrict the RMSD matrix to for the current run.

## Dependencies

Python 3, `numpy`, `matplotlib`, `biopython` (`Bio.PDB`).

## Note

This is the canonical copy. Identical working copies exist per run/ligand/relaxation-state under `1_MVP-PreDock/*/3_ResidueMatrix/`, e.g. `Rank1/3_ResidueMatrix/{Nonrelaxed,Relaxed}/` and `Rank1-3/3_ResidueMatrix/Benidipine/{Nonrelaxed,Relaxed}/` — these templates were synced from the working copies on 2026-11-21 (previous versions: `_backup_Scripts_20261121_*` one level up).
