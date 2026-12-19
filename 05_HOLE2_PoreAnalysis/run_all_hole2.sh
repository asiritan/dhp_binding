#!/bin/bash
# run_all_hole2.sh
#
# Runs HOLE2 on every PDB in pdbs/ (see build_hole2_pdbs.py, which stages
# that directory with 4-digit-coded filenames), writing per-model results
# under hole_runs/. Safe to invoke from any working directory -- PDB_DIR and
# WORKDIR are resolved relative to this script's own location, not the
# caller's cwd.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PDB_DIR="${PDB_DIR:-$SCRIPT_DIR/pdbs}"
WORKDIR="${WORKDIR:-$SCRIPT_DIR/hole_runs}"
# parse_hole_log.py needs pandas -- default to plain "python3" for standalone
# use, but if the caller (e.g. model_validation_pipeline.sh) exported
# PYTHON_BIN pointing at an interpreter it already knows has the pipeline's
# dependencies installed, use that instead.
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d "$PDB_DIR" ] || [ -z "$(ls -A "$PDB_DIR"/*.pdb 2>/dev/null)" ]; then
  echo "ERROR: no PDBs found in $PDB_DIR -- run build_hole2_pdbs.py first." >&2
  exit 1
fi

mkdir -p "$WORKDIR"
cd "$WORKDIR"
for pdb in "$PDB_DIR"/*.pdb; do
    base=$(basename "$pdb" .pdb)
    echo "Processing $base"
    mkdir -p "$base"
    cp "$pdb" "$base/"
    cd "$base"
    # Make input file
    "$PYTHON_BIN" "$SCRIPT_DIR/make_hole_inp.py" "$base.pdb"
    echo "HOLE input written for $base"
    # Run HOLE2
    "$SCRIPT_DIR/run_hole.sh" "$base.inp"
    echo "HOLE run complete for $base"
    # Parse log for Excel
    "$PYTHON_BIN" "$SCRIPT_DIR/parse_hole_log.py" "$base.log"
    echo "Excel written for $base"
    cd ../
done
echo "All HOLE runs complete."
