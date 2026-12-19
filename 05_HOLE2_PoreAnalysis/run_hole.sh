#!/bin/bash
# run_hole.sh <input.inp>
#
# Runs the `hole` binary on a HOLE2 .inp file. Looks for `hole` on PATH
# first; if not found, tries to activate a conda environment that provides
# it (name configurable via HOLE2_CONDA_ENV, default "Hole2"; conda install
# location auto-discovered via `conda info --base`, no hardcoded path).
#
# Configuration (environment variables, all optional):
#   HOLE2_CONDA_ENV   Name of the conda env providing `hole`. Default: "Hole2".
set -e

if [ -z "$1" ]; then
	echo "Usage: run_hole.sh <input.inp>"
	exit 1
fi

INP="$1"
TAG=$(basename "$INP" .inp)
HOLE2_CONDA_ENV="${HOLE2_CONDA_ENV:-Hole2}"

if ! command -v hole >/dev/null 2>&1; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base 2>/dev/null)"
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1091
      source "$CONDA_BASE/etc/profile.d/conda.sh"
      conda activate "$HOLE2_CONDA_ENV" 2>/dev/null || true
    fi
  fi
fi

if ! command -v hole >/dev/null 2>&1; then
  echo "ERROR: 'hole' executable not found on PATH, and no working conda env" >&2
  echo "       named '$HOLE2_CONDA_ENV' was found to provide it." >&2
  echo "       Install HOLE2 and ensure 'hole' is on PATH, or set" >&2
  echo "       HOLE2_CONDA_ENV to the name of a conda env that has it." >&2
  exit 1
fi

hole < "$INP" > "${TAG}.log" 2>&1

echo "HOLE completed for $TAG"
