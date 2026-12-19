# 07_MD_LigandAnalysis

Full ligand-bound (benidipine) MD trajectory analysis — RMSD/RMSF, hydrogen bonds,
hydrophobic contacts, salt bridges, pi-stacking, and contact occupancy, per replica
and replicate-averaged across systems. Project location:
`4.5_Analysis/MD-LigandAnalysis/`.

Unlike the apo pipeline (frame-by-frame, `06_Apo_PocketGeometry`), these holo
(ligand-bound) systems are compiled into a single trajectory file per replica and
analyzed with this pipeline. The same curated pocket-residue set used in
`06_Apo_PocketGeometry` is reused here (kept in sync between `apo_utils.py` and
`md_utils.py`).

## Setup / one-time prep

| Script | Purpose |
|---|---|
| `make_companion_pdb.py` | Stampede3-side (`cpptraj` on PATH, AmberTools25 env): builds the plain-PDB companion topology each analysis script loads alongside its trajectory. |
| `map_8fd7_residues.py` | Maps the curated focus-residue numbering (defined against WT_BEN) onto the 8FD7 system's different native residue numbering. |

## Orchestrator

| Script | Purpose |
|---|---|
| `md_analysis.py` | MD Analysis Orchestrator — runs all (or selected) of the per-replica plot scripts below in one go. |

## Per-replica diagnostic plots (run via the orchestrator, or individually)

| Script | Purpose |
|---|---|
| `plot_rmsd.py` | Ligand RMSD over time (heavy atoms, vs. frame 0, no superposition). |
| `plot_rmsf_ligand.py` | Per-atom RMSF of ligand heavy atoms, colored by element. |
| `plot_rmsf_pocket.py` | Per-residue C-alpha RMSF of binding-pocket contact residues, colored by domain. |
| `plot_trajectory.py` | Ligand center-of-mass trajectory (XY plane) with protein C-alpha background. |
| `plot_hbonds.py` | Hydrogen-bond timeline heatmap (binary) + frequency bar chart. |
| `plot_hydrophobic.py` | Hydrophobic interaction timeline + frequency. |
| `plot_saltbridges.py` | Salt bridge / ionic interaction timeline + frequency. |
| `plot_pistacking.py` | Pi-stacking / pi-cation: ring-center distance + ring-normal angle over time. |
| `plot_contact_frequency.py` | Contact frequency bar chart: % of frames each residue is within cutoff of ligand. |
| `plot_interaction_summary.py` | Grouped bar chart per residue showing fraction of time in each interaction type. |
| `plot_heatmap.py` | Ligand-residue minimum-distance heatmap (residue x time). |
| `plot_atom_atom_contact.py` | Ligand atom x protein atom contact scatter. |
| `plot_atom_residue_contact.py` | Ligand atom x protein residue contact scatter. |

## Replicate-averaged comparison + statistics

| Script | Purpose |
|---|---|
| `export_rmsd_rmsf.py` | Per-replica global protein backbone RMSD, ligand RMSD, and pocket/ligand RMSF, exported to CSV for downstream comparison. |
| `export_interaction_occupancy.py` | Per-replica H-bond / hydrophobic-contact occupancy, exported to CSV. |
| `ben_replicate_comparison.py` | Replicate-averaged RMSD/RMSF/ligand-RMSF comparison plots across all systems. |
| `plot_occupancy_bars.py` | Replica-averaged H-bond / hydrophobic-contact occupancy bar charts. |
| `ben_pocket_statistics.py` | Welch's t-test (replica-mean level) + Benjamini-Hochberg FDR correction on pocket RMSF, ligand RMSD, and ligand functional-group RMSF. |

## Shared

| Script | Purpose |
|---|---|
| `md_utils.py` | Shared constants, helpers, and analysis functions used by all plot scripts — the curated focus-residue set (kept in sync with `apo_utils.py` in `06_Apo_PocketGeometry`). |
| `plot_style.py` | Shared matplotlib rcParams (fonts/sizes) used by every figure in this manuscript. |

## Usage

Every script takes its input/output directories as command-line flags — pass `-h` to
any script for its exact options. These are template copies developed and run on
macOS; `make_companion_pdb.py` is meant to run on the HPC cluster (Stampede3) side,
inside an AmberTools25 conda environment with `cpptraj` on `PATH`.
