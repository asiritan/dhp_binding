# 01 — Model Validation Pipeline (orchestrator)

**Stage in the project:** `1_MVP-PreDock` (pre-docking model validation: AlphaFold models vs reference structures).

## What's here

| Script | Usage |
|---|---|
| `model_validation_pipeline.sh` | Top-level driver. Runs the Global RMSD matrix, Residue RMSD matrix (each followed by the Backbone | Sidechain panel step), Ligand-Sphere RMSD, and (if available) the HOLE2 pore-radius stage, in sequence, over one data directory. |

## Usage

```bash
bash model_validation_pipeline.sh [/path/to/your/data/dir]
```

The argument is the **base directory** for one analysis run — it must be laid out like `Rank1/`, `Rank1-3/`, or `All_Rank1-3/` elsewhere in this project (i.e. containing `1_LigandSphere/`, `2_GlobalMatrix/`, `3_ResidueMatrix/`, and optionally `4_Hole2/`). If omitted, it falls back to a hardcoded default path — pass your own path rather than relying on that.

### Optional environment overrides

| Variable | Purpose | Default |
|---|---|---|
| `PYTHON_BIN` | Python interpreter for every stage | auto-detected (`python3.11` → `python3` → `python`) |
| `VMD_BIN` | VMD executable (HOLE2 stage) | `vmd` |
| `HOLE2_CONDA_ENV` | conda env providing `hole` (HOLE2 stage) | `Hole2` |
| `HOLE_RAD_FILE` | HOLE radius file (e.g. `simple.rad`) | auto-discovered |

## Depends on

This script calls into the scripts in [`../02_GlobalRMSD_Matrix`](../02_GlobalRMSD_Matrix), [`../03_ResidueRMSD_Matrix`](../03_ResidueRMSD_Matrix), [`../04_LigandSphere_RMSD`](../04_LigandSphere_RMSD), and [`../05_HOLE2_PoreAnalysis`](../05_HOLE2_PoreAnalysis). The HOLE2 stage is Linux-only in practice (no reliable macOS build) — on macOS it is expected to skip with a warning rather than fail the pipeline.

## Note

This is the canonical copy. The actual per-run copies that produced existing results live under `1_MVP-PreDock/Rank1/`, `1_MVP-PreDock/Rank1-3/`, and `1_MVP-PreDock/All_Rank1-3/` — they are untouched by this reorganization.
