# 09_MD_Simulation_Setup

MD simulation setup: positional-restraint generation and the SLURM job driver used for
minimization -> equilibration -> production on all apo and ligand-bound (benidipine)
systems (stages 6 and 7). Numbered last since it was added after the original 01-08
template sweep, but it runs chronologically *before* stages 6/7 in the project's own
workflow: validated models (stages 1-5) and/or docked poses (stage 8) are set up and
simulated here first, then analyzed by 06_Apo_PocketGeometry / 07_MD_LigandAnalysis.

Generalized 2026-12-21 so both scripts work for another ion channel and/or another
SLURM cluster, not just this project's CaV1.2/Stampede3 setup — see each script's own
docstring/header comment for the exact customization points.

| Script | Purpose |
|---|---|
| `create_xy_restraints_updated.py` | Generates AMBER PMEMD positional-restraint (`.rst`) files from a PDB structure. Residue ranges, atom selection, and restrained axes come from a JSON `--config` (see `restraint_config_example_cav1.2.json`) or, with `--all-atoms`, a zero-config default that restrains every protein atom (xy-only) for any PDB. |
| `restraint_config_example_cav1.2.json` | This project's own restraint-set config (the 4-domain pore-domain selection used for CaV1.2) — a worked example, not a required input; copy and edit `residue_ranges`/`fxyz` for a different channel. |
| `pmemd24_t04_r1.srun.templ` | Per-GPU-rank minimization -> equilibration -> production driver, launched as one task of an outer multi-program srun/ibrun job (not included here — it hardcodes this project's Stampede3 account paths). Cluster paths, executable names, file-naming convention, equilibration schedule, and the production-phase restraint-tapering schedule are all overridable via environment variables; defaults reproduce this project's own CaV1.2 protocol. |

**Not included here:** the outer SLURM submission script that launches `pmemd24_t04_r1.srun.templ`
as a multi-program job (hardcodes this project's Stampede3 account paths, same reason the
`07_MD_LigandAnalysis`/`08_Docking` per-batch job scripts are excluded — see those folders'
own READMEs) — and the CHARMM-GUI-generated `.mdin` files themselves (`step6.N_equilibration.mdin`,
`step7_production*.mdin`), which are produced per-system by CHARMM-GUI's Membrane Builder /
Amber input generator, not by any script in this repo.

**Usage:**

```bash
# Generate this project's own 3-tier CaV1.2 restraint set
python create_xy_restraints_updated.py --pdb step5_input.pdb \
    --config restraint_config_example_cav1.2.json --out-dir .

# Or, for a different channel with no custom config: restrain every protein atom, xy-only
python create_xy_restraints_updated.py --pdb system.pdb --all-atoms
```

```bash
# On the cluster, per replica (after setting AMBER_ENV_SCRIPT etc. for your own cluster):
export AMBER_ENV_SCRIPT=/path/to/your/amber/env/setup.sh
export RUNNUM=0   # this task's GPU index, from the outer multi-program launcher
bash pmemd24_t04_r1.srun.templ
```
