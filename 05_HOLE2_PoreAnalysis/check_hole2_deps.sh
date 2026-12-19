#!/bin/bash
# check_hole2_deps.sh
#
# Preflight check for the Hole2 stage: verifies VMD, HOLE2 ('hole'), and a
# HOLE radius file are all available, without actually running anything.
# Prints a status line per dependency and exits 0 only if everything needed
# to run the Hole2 stage is present -- exits 1 otherwise, so callers (e.g.
# model_validation_pipeline.sh) can skip the stage with a clear warning
# instead of failing the whole pipeline.
#
# HOLE2 itself is Linux-only in practice (no reliable macOS build), so a
# non-zero exit here on macOS is expected, not a bug -- this script exists
# so that's a clean, informative skip rather than a confusing failure deep
# inside a HOLE2 run.
#
# Configuration (environment variables, all optional):
#   VMD_BIN          Path/name of the VMD executable. Default: "vmd".
#   HOLE2_CONDA_ENV   Name of a conda env providing `hole`. Default: "Hole2".
#   HOLE_RAD_FILE     Path to the HOLE radius file (e.g. simple.rad).

VMD_BIN="${VMD_BIN:-vmd}"
HOLE2_CONDA_ENV="${HOLE2_CONDA_ENV:-Hole2}"

ok=1

echo "Hole2 dependency check ($(uname -s)):"

# --- VMD ---
if command -v "$VMD_BIN" >/dev/null 2>&1; then
  echo "  [ok]   VMD found: $(command -v "$VMD_BIN")"
else
  echo "  [MISS] VMD not found (looked for '$VMD_BIN' on PATH)."
  echo "         Install VMD, or set VMD_BIN to its full path."
  ok=0
fi

# --- HOLE2 ('hole') ---
if command -v hole >/dev/null 2>&1; then
  echo "  [ok]   hole found: $(command -v hole)"
elif command -v conda >/dev/null 2>&1 \
     && CONDA_BASE="$(conda info --base 2>/dev/null)" \
     && [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ] \
     && ( source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate "$HOLE2_CONDA_ENV" 2>/dev/null && command -v hole >/dev/null 2>&1 ); then
  echo "  [ok]   hole found via conda env '$HOLE2_CONDA_ENV'"
else
  echo "  [MISS] hole not found on PATH, and no working conda env named"
  echo "         '$HOLE2_CONDA_ENV' provides it."
  echo "         Install HOLE2 and ensure 'hole' is on PATH, or set"
  echo "         HOLE2_CONDA_ENV to the name of a conda env that has it."
  echo "         Note: HOLE2 has no reliable macOS build -- this is"
  echo "         expected to fail on macOS; use a Linux workstation."
  ok=0
fi

# --- HOLE radius file ---
RAD_CANDIDATES=(
  "$HOLE_RAD_FILE"
  "${CONDA_PREFIX:+$CONDA_PREFIX/share/hole2/rad/simple.rad}"
  "$HOME/hole2/rad/simple.rad"
  "/usr/local/hole2/rad/simple.rad"
  "/usr/share/hole2/rad/simple.rad"
  "/opt/hole2/rad/simple.rad"
)
rad_found=""
for c in "${RAD_CANDIDATES[@]}"; do
  if [ -n "$c" ] && [ -f "$c" ]; then
    rad_found="$c"
    break
  fi
done
if [ -n "$rad_found" ]; then
  echo "  [ok]   HOLE radius file found: $rad_found"
else
  echo "  [MISS] No HOLE radius file found (e.g. simple.rad)."
  echo "         Set HOLE_RAD_FILE to its path."
  ok=0
fi

if [ "$ok" -eq 1 ]; then
  echo "Hole2 stage: all dependencies present."
  exit 0
else
  echo "Hole2 stage: dependencies missing (see [MISS] lines above) -- skipping."
  exit 1
fi
