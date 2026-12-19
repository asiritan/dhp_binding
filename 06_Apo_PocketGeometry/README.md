# 06_Apo_PocketGeometry

Pocket-geometry comparison for the apo (no-ligand) CaV1.2 MD simulations — relaxed vs.
nonrelaxed models, wild-type vs. each clinical/experimental mutant. Project location:
`2.5_Analysis/Apo-PocketGeometry/`.

Pairwise minimum heavy-atom distances among a curated set of pocket residues
(`apo_utils.py`) are used as a "pocket geometry fingerprint" to diff across simulation
stages, relaxed vs. nonrelaxed protocols, and mutants.

## Publication pipeline (run in this order)

| Script | Purpose |
|---|---|
| `apo_trajectory_metrics.py` | Per-replica full-production-trajectory RMSD/RMSF/pocket-distance metrics. |
| `apo_metrics_plots.py` | Per-replica plots from `apo_trajectory_metrics.py`'s CSV output. |
| `apo_replicate_comparison.py` | Replicate-averaged RMSD/RMSF comparison plots across mutants. |
| `apo_pocket_statistics.py` | Welch's t-test (replica-mean level) + Benjamini-Hochberg FDR correction on pocket RMSF and pairwise pocket distances. |
| `apo_pocket_difference_heatmap.py` | WT-minus-mutant pocket-geometry difference heatmaps, with FDR-significant pairs overlaid. |
| `apo_pocket_relaxed_vs_nonrelaxed.py` | Grouped-bar and reproducibility-scatter plots comparing a mutant's Nonrelaxed- vs. Relaxed-protocol effect sizes. |
| `analyze_pub_frames.py` | Publication version: reads the `pick_frames.py`-extracted `pub_frames_L1158` snapshots (all mutants x relaxed/nonrelaxed x 4 replicas x 5 stages), averages the pocket-distance matrix over replicas, writes long/mean+SD CSVs and relaxed-vs-nonrelaxed heatmap grids. |

## Shared / supporting

| Script | Purpose |
|---|---|
| `apo_utils.py` | Shared constants and helpers — the curated focus-residue set (kept in sync with `md_utils.py` in `07_MD_LigandAnalysis`). |
| `plot_style.py` | Shared matplotlib rcParams (fonts/sizes) used by every figure in this manuscript. |
| `pocket_geometry.py` | Single-frame distance matrix + CSV, for one PDB. |

## Legacy / one-off (pre-dates the Stampede3 by-time, multi-replica pipeline above)

| Script | Purpose |
|---|---|
| `extract_apo_frames.py` | Extract 5 single-frame PDB snapshots from one AMBER/CHARMM-GUI apo run (frame-count based, single run directory). |
| `compare_apo_frames.py` | Compare pocket geometry across relaxed vs. nonrelaxed models (frame-count based, no replica averaging). |
| `extract_apo_trajectory.py` | Stampede3-side: concatenate one apo replica's production segments into a single stripped, autoimaged trajectory. Run inside the AmberTools25 conda env (`cpptraj` on PATH). |

## Usage

Every script takes its input/output directories as command-line flags (e.g.
`--metrics-dir`, `--out-dir`, `--stats-csv`) — pass `-h` to any script for its exact
options. None of these scripts have the raw per-system directory names hardcoded, so
they can be pointed at any matching local copy of the project's apo metrics tree.

These are template copies developed and run on macOS; `extract_apo_trajectory.py` is
meant to run on the HPC cluster (Stampede3) side, inside an AmberTools25 conda
environment with `cpptraj` on `PATH`.
