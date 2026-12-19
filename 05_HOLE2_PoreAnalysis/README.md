# 05 — HOLE2 Pore-Radius Analysis

**Stage in the project:** `1_MVP-PreDock/*/4_Hole2` — runs the HOLE2 program to compute pore-radius profiles along the channel axis for each model, then collects and plots the results.

HOLE2 itself is **Linux-only in practice** (no reliable macOS build); `check_hole2_deps.sh` exists so this stage skips cleanly with a warning on macOS instead of failing the whole pipeline.

## Pipeline order

| Step | Script | Usage |
|---|---|---|
| 0 | `check_hole2_deps.sh` | Preflight check: verifies VMD, HOLE2 (`hole`), and a HOLE radius file are all available. Exits 0 only if everything needed is present; exits 1 (with a clear reason) otherwise. |
| 1 | `hole2_naming.py` | Module (not run directly): derives a compact 4-character code (`<residue letter><location digit><rank digit><U\|R>`, or `WT<rank><U\|R>` for wild-type) for each model, since HOLE2's fixed-width I/O is unreliable with long descriptive filenames. |
| 2 | `build_hole2_pdbs.py` | Stages a `pdbs/` directory: reads label-cleaned PDBs from a Relaxed and a Nonrelaxed directory, renames each to its `hole2_naming.py` code, and writes `hole2_code_mapping.csv` to trace codes back to original filenames. |
| 3 | `make_hole_inp.py` | For one structure: computes the pore center with VMD, then writes a HOLE2 `.inp` file for it. |
| 4 | `run_hole.sh` | Runs the `hole` binary on one `.inp` file (finds `hole` on PATH, or activates a conda env — configurable via `HOLE2_CONDA_ENV`, default `Hole2`). |
| 5 | `run_all_hole2.sh` | Runs HOLE2 on every PDB in `pdbs/`, writing per-model results under `hole_runs/`. Resolves paths relative to its own location, so it's safe to call from any cwd. |
| 6 | `parse_hole_log.py` | Parses one HOLE2 `.log` file into z-position / pore-radius value pairs (uses `pandas`). |
| 7 | `plot_hole2_tab.py` | Plots pore-radius-vs-Z profiles from a collected results spreadsheet (`master_hole_results.xlsx`), one or all tabs. |
| 7′ | `plot_hole2_selected_models.py` | Companion to `plot_hole2_tab.py` (not a replacement): plots a fixed subset of models with fixed colors/legend order, zoomed to a specific Z-range, as Nonrelaxed/Relaxed side-by-side panels sharing one legend. Writes to a separate `plots_selected/` subdirectory. |

## Usage

```bash
bash check_hole2_deps.sh                     # 0: preflight
python3 build_hole2_pdbs.py --relaxed_dir ../2_GlobalMatrix/Relaxed \
    --nonrelaxed_dir ../2_GlobalMatrix/Nonrelaxed --out_dir pdbs   # 2
bash run_all_hole2.sh                        # 3-6, looped over pdbs/
python3 plot_hole2_tab.py                    # 7
python3 plot_hole2_selected_models.py        # 7' (optional)
```

`model_validation_pipeline.sh` (see [`../01_ModelValidation_Pipeline`](../01_ModelValidation_Pipeline)) drives steps 0–6 automatically when HOLE2/VMD are available.

## Configuration (environment variables)

| Variable | Used by | Default |
|---|---|---|
| `VMD_BIN` | `make_hole_inp.py` | `vmd` |
| `HOLE_RAD_FILE` | `make_hole_inp.py` | auto-discovered from common install paths |
| `HOLE2_CONDA_ENV` | `run_hole.sh`, `run_all_hole2.sh` | `Hole2` |
| `PYTHON_BIN` | `run_all_hole2.sh` (for `parse_hole_log.py`, needs `pandas`) | `python3` |

## Dependencies

VMD, HOLE2 (`hole` binary, Linux), Python 3 with `pandas` and `matplotlib`.

## Note

This is the canonical copy. Identical working copies exist under `1_MVP-PreDock/{Rank1,Rank1-3,All_Rank1-3}/4_Hole2/` — those are untouched.
