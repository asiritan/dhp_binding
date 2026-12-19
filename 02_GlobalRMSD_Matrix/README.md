# 02 — Global RMSD Matrix

**Stage in the project:** `1_MVP-PreDock/*/2_GlobalMatrix` — pairwise whole-structure RMSD between all models in a run (e.g. all AlphaFold ranks/mutants), at three resolutions.

## What's here

| Script | Usage |
|---|---|
| `rmsd_matrix_CA.py` | Pairwise RMSD matrix using only Cα atoms. |
| `rmsd_matrix_backbone.py` | Pairwise RMSD matrix using backbone atoms (N, CA, C, O). |
| `rmsd_matrix_sidechain.py` | Pairwise RMSD matrix using the intersection of residues **and** sidechain atom names present in all models (Kabsch alignment, numpy-only). |
| `rmsd_matrix_panel.py` | Backbone \| Sidechain two-panel heatmap with **one shared color scale and one colorbar** ("RMSD (Å)"), built from the BB and SC CSVs written by the two scripts above. Panel titles are just "Backbone" / "Sidechain" (say global vs pocket in the figure caption). Scale = 0 to the largest value across all `--scale_csv` files. |
| `label_cleaner.py` | Shared helper: normalizes AlphaFold-style filenames (e.g. `E1135K_rank_001_model_4_cut...`) into short labels like `E1135K_R1`. Used by all three RMSD scripts above. |

## Usage

```bash
python3 rmsd_matrix_CA.py --dir . --out_csv rmsd_ca.csv --out_png rmsd_ca.png
python3 rmsd_matrix_backbone.py --dir . --out_csv rmsd_bb.csv --out_png rmsd_bb.png
python3 rmsd_matrix_sidechain.py --dir . --out_csv rmsd_sc.csv --out_png rmsd_sc.png

# Backbone | Sidechain panel (shared scale; add --scale_csv for sibling matrices to share a scale)
python3 rmsd_matrix_panel.py --bb_csv rmsd_bb.csv --sc_csv rmsd_sc.csv --out_png rmsd_bb-sc.png
```

Run from a directory of PDB models (or point `--dir` at one). Each script writes a CSV of pairwise RMSD values plus a heatmap PNG (blue→red `coolwarm` for every mode; tick labels drop `rel_`, the seed suffix and a trailing `_R1`; in a combined Relaxed+Nonrelaxed matrix, Nonrelaxed models come first and black lines split it into quadrants with bold Nonrelaxed/Relaxed group labels), and appends to a per-stage log file (`<StageDir>.log`) — if run from a `Relaxed`/`Nonrelaxed`/`Combined` subdirectory, the log is written one level up so all runs touching one stage accumulate in a single file.

## Dependencies

Python 3, `numpy`, `matplotlib`, `biopython` (`Bio.PDB`).

## Note

This is the canonical copy of a script duplicated identically across every `Rank1/`, `Rank1-3/`, and `All_Rank1-3/2_GlobalMatrix/` (and their `Relaxed`/`Nonrelaxed`/`Combined` subfolders) in `1_MVP-PreDock/` — these templates were synced from the working copies on 2026-11-21 (the previous versions are in `_backup_Scripts_20261121_*` one level up).
