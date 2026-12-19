#!/bin/bash
set -euo pipefail

# ============================================================
# Usage:
#   bash model_validation_pipeline.sh [/path/to/your/data/dir]
#
# The argument is the BASE directory for this run -- point it at any
# directory laid out like Rank1/, Rank1-3/, or All_Rank1-3/ in this repo
# (i.e. containing 1_LigandSphere/, 2_GlobalMatrix/, 3_ResidueMatrix/, and
# optionally 4_Hole2/). If omitted, BASE defaults to the path below --
# change that default, or just always pass a path explicitly, to point this
# at your own data directory.
#
# Optional environment variable overrides:
#   PYTHON_BIN        Python interpreter to use for every stage. Auto-detected
#                      (tries python3.11, then python3, then python) if unset.
#   VMD_BIN            (Hole2 stage) VMD executable. Default: "vmd".
#   HOLE2_CONDA_ENV    (Hole2 stage) conda env providing `hole`. Default: "Hole2".
#   HOLE_RAD_FILE      (Hole2 stage) path to a HOLE radius file (e.g. simple.rad).
#
# Also edit LIGANDS / LIGAND_CODES below to match the ligand(s) your
# BASE/1_LigandSphere/<Ligand>/ directories are set up for.
# ============================================================

BASE="${1:-$HOME/Downloads/Publications/IV_SI_08-2026/1_MVP-PreDock/Rank1-3}"

# -----------------------------
# Sanity checks
# -----------------------------
if [[ ! -d "$BASE" ]]; then
  echo "ERROR: BASE directory does not exist: $BASE"
  exit 1
fi

if [[ ! -d "$BASE/1_LigandSphere" || ! -d "$BASE/2_GlobalMatrix" || ! -d "$BASE/3_ResidueMatrix" ]]; then
  echo "ERROR: BASE directory must contain:"
  echo "  1_LigandSphere/"
  echo "  2_GlobalMatrix/"
  echo "  3_ResidueMatrix/"
  echo ""
  echo "You gave: $BASE"
  exit 1
fi

# -----------------------------
# Python interpreter: configurable + auto-detected, so the same pipeline
# runs on machines where "python3.11" isn't the exact binary name on PATH
# (e.g. many Linux distros default to a different python3.x). Override by
# setting PYTHON_BIN before running, e.g.:
#   PYTHON_BIN=python3.12 bash model_validation_pipeline.sh /path/to/data
# -----------------------------
if [[ -n "${PYTHON_BIN:-}" ]]; then
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: PYTHON_BIN=$PYTHON_BIN was set but is not on PATH." >&2
    exit 1
  fi
else
  PYTHON_BIN=""
  for candidate in python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "ERROR: No Python interpreter found (tried python3.11, python3, python)." >&2
    echo "       Install Python 3, or set PYTHON_BIN to its path." >&2
    exit 1
  fi
fi
export PYTHON_BIN   # inherited by run_all_hole2.sh, so Hole2's own python calls use the same interpreter

# -----------------------------
# Pipeline-level logging: tee everything printed from here on to a log file
# (in addition to the per-script .log files each stage writes on its own),
# plus a run summary header/footer with timing and pass/fail status.
# -----------------------------
LOGFILE="$BASE/pipeline_run.log"
PIPELINE_START_EPOCH=$(date +%s)
PIPELINE_START_HUMAN=$(date "+%Y-%m-%d %H:%M:%S")

exec > >(tee -a "$LOGFILE") 2>&1

finish () {
  local exit_code=$?
  local end_epoch end_human duration
  end_epoch=$(date +%s)
  end_human=$(date "+%Y-%m-%d %H:%M:%S")
  duration=$(( end_epoch - PIPELINE_START_EPOCH ))
  echo ""
  echo "============================================================"
  if [[ $exit_code -eq 0 ]]; then
    echo "PIPELINE RUN END: $end_human (SUCCESS, ${duration}s)"
  else
    echo "PIPELINE RUN END: $end_human (FAILED, exit=$exit_code, ${duration}s)"
  fi
  echo "============================================================"
}
trap finish EXIT

# -----------------------------
# Ligands (bash 3.2 safe)
# -----------------------------
LIGANDS=("Benidipine")
LIGAND_CODES=("A1AC8_A_2311")

echo ""
echo "============================================================"
echo "PIPELINE RUN START: $PIPELINE_START_HUMAN"
echo "BASE: $BASE"
echo "LIGANDS: ${LIGANDS[*]}"
echo "LOG: $LOGFILE"
echo "============================================================"

# -----------------------------
# Script names
# -----------------------------
RMSD_TWO_SPHERE="rmsd_two_sphere2.py"

LABEL_CLEANER="label_cleaner.py"
MATRIX_CA="rmsd_matrix_CA.py"
MATRIX_BB="rmsd_matrix_backbone.py"
MATRIX_SC="rmsd_matrix_sidechain.py"

RES_MATRIX="residue_list_rmsd_matrix.py"
PANEL="rmsd_matrix_panel.py"   # Backbone | Sidechain panel, one shared colorbar

# -----------------------------
# Parameters
# -----------------------------
CHAIN="A"
TEMPLATE_IDX="0"
RADIUS="10"
DELTA="5"

SUBDIRS=("Relaxed" "Nonrelaxed")

run_in_dir () {
  local d="$1"
  shift
  if [[ -d "$d" ]]; then
    echo "------------------------------------------------------------"
    echo ">> Entering: $d"
    echo ">> Running: $*"
    ( cd "$d" && eval "$*" )
  else
    echo "!! Skipping (missing dir): $d"
  fi
}

# ============================================================
# 1) LigandSphere
# ============================================================
echo ""
echo "==================== 1_LigandSphere ========================"

peer_of () {
  # SUBDIRS is always ("Relaxed" "Nonrelaxed"); return the other one.
  if [[ "$1" == "Relaxed" ]]; then echo "Nonrelaxed"; else echo "Relaxed"; fi
}

for i in "${!LIGANDS[@]}"; do
  LIG="${LIGANDS[$i]}"
  LIGCODE="${LIGAND_CODES[$i]}"

  LIGDIR="$BASE/1_LigandSphere/$LIG"

  # Pass 1: clean labels and compute each subdir's RMSD CSVs (once -- the
  # analysis previously ran twice per subdir, once via rmsd_two_sphere2.py
  # and once via the now-merged rmsd_two_sphere2_WTsubtraction.py, just to
  # get two plot styles from the same numbers). --wt_subtraction true
  # additionally generates the WT-baseline delta plots from that one pass.
  # Plots from this pass are provisional -- the peer subdir's CSVs may not
  # exist yet, so its data can't be folded into the y-axis scale.
  for SR in "${SUBDIRS[@]}"; do
    TARGET="$LIGDIR/${SR}"
    PEER_TARGET="$LIGDIR/$(peer_of "$SR")"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $LABEL_CLEANER ./*.pdb"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $RMSD_TWO_SPHERE --dir . --chain $CHAIN --template_idx $TEMPLATE_IDX --radius $RADIUS --delta $DELTA --ligand $LIGCODE --no-save-aligned --peer_dir $PEER_TARGET --wt_subtraction true"
  done

  # Pass 2: now that both subdirs have CSVs, regenerate plots so Relaxed and
  # Nonrelaxed share one y-axis scale regardless of which ran first above.
  for SR in "${SUBDIRS[@]}"; do
    TARGET="$LIGDIR/${SR}"
    PEER_TARGET="$LIGDIR/$(peer_of "$SR")"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $RMSD_TWO_SPHERE --dir . --chain $CHAIN --template_idx $TEMPLATE_IDX --radius $RADIUS --delta $DELTA --ligand $LIGCODE --no-save-aligned --peer_dir $PEER_TARGET --wt_subtraction true"
  done

  # --- Combined: a single split-violin comparing Relaxed vs Nonrelaxed RMSD
  # distributions directly, pooled from the two CSVs above (no full re-run of
  # the residue/atom-level analysis).
  run_in_dir "$LIGDIR/Combined" \
    "$PYTHON_BIN combined_violin.py --relaxed_dir ../Relaxed --nonrelaxed_dir ../Nonrelaxed --out_dir ."

  # --- Combined: two-way ANOVA (Group x Mutant) on the same pooled data,
  # written as a CSV + plain-language summary log (no plot annotation).
  run_in_dir "$LIGDIR/Combined" \
    "$PYTHON_BIN combined_anova.py --relaxed_dir ../Relaxed --nonrelaxed_dir ../Nonrelaxed --out_dir ."
done

# ============================================================
# 2) GlobalMatrix (Relaxed + Nonrelaxed)
# ============================================================
echo ""
echo "==================== 2_GlobalMatrix ========================="

GM_ROOT="$BASE/2_GlobalMatrix"

# Pass 1: clean labels and compute each subdir's RMSD matrices. Heatmaps from
# this pass are provisional -- the peer subdir's CSV may not exist yet, so
# its range can't be folded into the color scale.
for SR in "${SUBDIRS[@]}"; do
  GM="$GM_ROOT/$SR"

  run_in_dir "$GM" "rm -f *.csv *.png"
  run_in_dir "$GM" "$PYTHON_BIN $LABEL_CLEANER ./*.pdb"

  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_CA --dir . --out_csv cav12_${SR}_CA.csv --out_png cav12_${SR}_CA.png"
  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_BB --dir . --out_csv cav12_${SR}_BB.csv --out_png cav12_${SR}_BB.png"
  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_SC --dir . --out_csv cav12_${SR}_SC.csv --out_png cav12_${SR}_SC.png"
done

# Pass 2: now that both subdirs have CSVs, regenerate heatmaps with
# --peer_csv so Relaxed and Nonrelaxed share one color scale regardless of
# which ran first above.
for SR in "${SUBDIRS[@]}"; do
  GM="$GM_ROOT/$SR"
  PEER="$(peer_of "$SR")"
  PEER_GM="$GM_ROOT/$PEER"

  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_CA --dir . --out_csv cav12_${SR}_CA.csv --out_png cav12_${SR}_CA.png --peer_csv $PEER_GM/cav12_${PEER}_CA.csv"
  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_BB --dir . --out_csv cav12_${SR}_BB.csv --out_png cav12_${SR}_BB.png --peer_csv $PEER_GM/cav12_${PEER}_BB.csv"
  run_in_dir "$GM" "$PYTHON_BIN $MATRIX_SC --dir . --out_csv cav12_${SR}_SC.csv --out_png cav12_${SR}_SC.png --peer_csv $PEER_GM/cav12_${PEER}_SC.csv"
done

# --- Combined: one all-vs-all matrix mixing Relaxed and Nonrelaxed poses
# together, so e.g. a mutant's relaxed and nonrelaxed pose can be compared
# directly in the same matrix. Rebuilt from the (already label-cleaned)
# Relaxed/Nonrelaxed PDBs each run so it never goes stale relative to them.
GM_COMBINED="$GM_ROOT/Combined"
mkdir -p "$GM_COMBINED"
cp "$GM_ROOT/Relaxed/"*.pdb "$GM_COMBINED/" 2>/dev/null || true
cp "$GM_ROOT/Nonrelaxed/"*.pdb "$GM_COMBINED/" 2>/dev/null || true

run_in_dir "$GM_COMBINED" "rm -f *.csv *.png"
run_in_dir "$GM_COMBINED" "$PYTHON_BIN $LABEL_CLEANER ./*.pdb"
run_in_dir "$GM_COMBINED" "$PYTHON_BIN $MATRIX_CA --dir . --out_csv cav12_Combined_CA.csv --out_png cav12_Combined_CA.png"
run_in_dir "$GM_COMBINED" "$PYTHON_BIN $MATRIX_BB --dir . --out_csv cav12_Combined_BB.csv --out_png cav12_Combined_BB.png"
run_in_dir "$GM_COMBINED" "$PYTHON_BIN $MATRIX_SC --dir . --out_csv cav12_Combined_SC.csv --out_png cav12_Combined_SC.png"

# --- Backbone | Sidechain two-panel heatmaps: one shared color scale (0 to
# the largest BB/SC value across Relaxed, Nonrelaxed and Combined) and one
# colorbar. Built from the CSVs above, so it must run after all three exist.
GM_SCALE_ARGS=""
for d in Relaxed Nonrelaxed Combined; do
  GM_SCALE_ARGS="$GM_SCALE_ARGS --scale_csv $GM_ROOT/$d/cav12_${d}_BB.csv --scale_csv $GM_ROOT/$d/cav12_${d}_SC.csv"
done
for d in Relaxed Nonrelaxed Combined; do
  run_in_dir "$GM_ROOT/$d" "$PYTHON_BIN $PANEL --bb_csv cav12_${d}_BB.csv --sc_csv cav12_${d}_SC.csv --out_png cav12_${d}_BB-SC.png $GM_SCALE_ARGS"
done

# ============================================================
# 3) ResidueMatrix
# ============================================================
echo ""
echo "==================== 3_ResidueMatrix ========================"

for i in "${!LIGANDS[@]}"; do
  LIG="${LIGANDS[$i]}"
  RMDIR="$BASE/3_ResidueMatrix/$LIG"

  if [[ ! -d "$RMDIR" && -d "$BASE/3_ResidueMatrix" ]]; then
    # Single-ligand layout: PDBs/Relaxed/Nonrelaxed live directly under
    # 3_ResidueMatrix/ instead of a per-ligand subfolder.
    RMDIR="$BASE/3_ResidueMatrix"
  fi

  # --- Pass 1: clean labels and compute CSVs for all three runs (top-level
  # combined + Relaxed + Nonrelaxed). Heatmaps from this pass are
  # provisional -- see pass 2 below, which shares one color scale per mode
  # (CA/backbone/sidechain) across all three runs.
  run_in_dir "$RMDIR" "$PYTHON_BIN $LABEL_CLEANER ./*.pdb"
  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode ca --out_csv ${LIG}_matrix_CA.csv --out_png ${LIG}_matrix_CA.png"
  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode backbone --out_csv ${LIG}_matrix_BB.csv --out_png ${LIG}_matrix_BB.png"
  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode sidechain --out_csv ${LIG}_matrix_SC.csv --out_png ${LIG}_matrix_SC.png"

  for SR in "${SUBDIRS[@]}"; do
    TARGET="$RMDIR/$SR"

    run_in_dir "$TARGET" "$PYTHON_BIN $LABEL_CLEANER ./*.pdb"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $RES_MATRIX --dir ./ --mode ca --out_csv ${LIG}_matrix_CA_${SR}.csv --out_png ${LIG}_matrix_CA_${SR}.png"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $RES_MATRIX --dir ./ --mode backbone --out_csv ${LIG}_matrix_BB_${SR}.csv --out_png ${LIG}_matrix_BB_${SR}.png"

    run_in_dir "$TARGET" \
      "$PYTHON_BIN $RES_MATRIX --dir ./ --mode sidechain --out_csv ${LIG}_matrix_SC_${SR}.csv --out_png ${LIG}_matrix_SC_${SR}.png"
  done

  # --- Pass 2: now that all three runs have CSVs, regenerate heatmaps with
  # --peer_csv listing every OTHER mode/run CSV for this ligand (up to 8
  # peers), so all 9 heatmaps -- top-level combined, Relaxed, and
  # Nonrelaxed, each in CA/backbone/sidechain -- share one universal color
  # scale. That makes it possible to see e.g. "sidechain deviates more than
  # backbone/CA" directly from color intensity, not just axis numbers.
  RELAXED_CSV_CA="$RMDIR/Relaxed/${LIG}_matrix_CA_Relaxed.csv"
  RELAXED_CSV_BB="$RMDIR/Relaxed/${LIG}_matrix_BB_Relaxed.csv"
  RELAXED_CSV_SC="$RMDIR/Relaxed/${LIG}_matrix_SC_Relaxed.csv"
  NONRELAXED_CSV_CA="$RMDIR/Nonrelaxed/${LIG}_matrix_CA_Nonrelaxed.csv"
  NONRELAXED_CSV_BB="$RMDIR/Nonrelaxed/${LIG}_matrix_BB_Nonrelaxed.csv"
  NONRELAXED_CSV_SC="$RMDIR/Nonrelaxed/${LIG}_matrix_SC_Nonrelaxed.csv"
  TOPLEVEL_CSV_CA="$RMDIR/${LIG}_matrix_CA.csv"
  TOPLEVEL_CSV_BB="$RMDIR/${LIG}_matrix_BB.csv"
  TOPLEVEL_CSV_SC="$RMDIR/${LIG}_matrix_SC.csv"

  ALL_MODE_CSVS=(
    "$TOPLEVEL_CSV_CA" "$TOPLEVEL_CSV_BB" "$TOPLEVEL_CSV_SC"
    "$RELAXED_CSV_CA" "$RELAXED_CSV_BB" "$RELAXED_CSV_SC"
    "$NONRELAXED_CSV_CA" "$NONRELAXED_CSV_BB" "$NONRELAXED_CSV_SC"
  )

  peer_flags_except () {
    # Build "--peer_csv X --peer_csv Y ..." for every path in
    # ALL_MODE_CSVS except the one this invocation is about to (re)write.
    local self="$1"
    local out=""
    for csv in "${ALL_MODE_CSVS[@]}"; do
      if [[ "$csv" != "$self" ]]; then
        out="$out --peer_csv $csv"
      fi
    done
    echo "$out"
  }

  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode ca --out_csv ${LIG}_matrix_CA.csv --out_png ${LIG}_matrix_CA.png $(peer_flags_except "$TOPLEVEL_CSV_CA")"
  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode backbone --out_csv ${LIG}_matrix_BB.csv --out_png ${LIG}_matrix_BB.png $(peer_flags_except "$TOPLEVEL_CSV_BB")"
  run_in_dir "$RMDIR" "$PYTHON_BIN $RES_MATRIX --dir ./ --mode sidechain --out_csv ${LIG}_matrix_SC.csv --out_png ${LIG}_matrix_SC.png $(peer_flags_except "$TOPLEVEL_CSV_SC")"

  run_in_dir "$RMDIR/Relaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode ca --out_csv ${LIG}_matrix_CA_Relaxed.csv --out_png ${LIG}_matrix_CA_Relaxed.png $(peer_flags_except "$RELAXED_CSV_CA")"
  run_in_dir "$RMDIR/Relaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode backbone --out_csv ${LIG}_matrix_BB_Relaxed.csv --out_png ${LIG}_matrix_BB_Relaxed.png $(peer_flags_except "$RELAXED_CSV_BB")"
  run_in_dir "$RMDIR/Relaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode sidechain --out_csv ${LIG}_matrix_SC_Relaxed.csv --out_png ${LIG}_matrix_SC_Relaxed.png $(peer_flags_except "$RELAXED_CSV_SC")"

  run_in_dir "$RMDIR/Nonrelaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode ca --out_csv ${LIG}_matrix_CA_Nonrelaxed.csv --out_png ${LIG}_matrix_CA_Nonrelaxed.png $(peer_flags_except "$NONRELAXED_CSV_CA")"
  run_in_dir "$RMDIR/Nonrelaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode backbone --out_csv ${LIG}_matrix_BB_Nonrelaxed.csv --out_png ${LIG}_matrix_BB_Nonrelaxed.png $(peer_flags_except "$NONRELAXED_CSV_BB")"
  run_in_dir "$RMDIR/Nonrelaxed" \
    "$PYTHON_BIN $RES_MATRIX --dir ./ --mode sidechain --out_csv ${LIG}_matrix_SC_Nonrelaxed.csv --out_png ${LIG}_matrix_SC_Nonrelaxed.png $(peer_flags_except "$NONRELAXED_CSV_SC")"

  # --- Backbone | Sidechain two-panel heatmaps (one shared colorbar), on the
  # same universal scale as the individual heatmaps above.
  PANEL_SCALE_ARGS=""
  for csv in "$TOPLEVEL_CSV_BB" "$TOPLEVEL_CSV_SC" "$RELAXED_CSV_BB" "$RELAXED_CSV_SC" "$NONRELAXED_CSV_BB" "$NONRELAXED_CSV_SC"; do
    PANEL_SCALE_ARGS="$PANEL_SCALE_ARGS --scale_csv $csv"
  done
  run_in_dir "$RMDIR" "$PYTHON_BIN $PANEL --bb_csv ${LIG}_matrix_BB.csv --sc_csv ${LIG}_matrix_SC.csv --out_png ${LIG}_matrix_BB-SC.png $PANEL_SCALE_ARGS"
  run_in_dir "$RMDIR/Relaxed" "$PYTHON_BIN $PANEL --bb_csv ${LIG}_matrix_BB_Relaxed.csv --sc_csv ${LIG}_matrix_SC_Relaxed.csv --out_png ${LIG}_matrix_BB-SC_Relaxed.png $PANEL_SCALE_ARGS"
  run_in_dir "$RMDIR/Nonrelaxed" "$PYTHON_BIN $PANEL --bb_csv ${LIG}_matrix_BB_Nonrelaxed.csv --sc_csv ${LIG}_matrix_SC_Nonrelaxed.csv --out_png ${LIG}_matrix_BB-SC_Nonrelaxed.png $PANEL_SCALE_ARGS"
done

# ============================================================
# 4) Hole2 (pore-radius profile via VMD + HOLE2)
# ============================================================
# HOLE2 has no reliable macOS build and is only exercised on a Linux
# workstation, so this stage checks its own dependencies (VMD, `hole`, a
# HOLE radius file) up front and skips itself with a clear warning if
# they're not available, rather than failing the whole pipeline. The models
# analyzed are the protein-only mutant/WT structures (no ligand present in
# these PDBs), so this reuses the same Relaxed/Nonrelaxed set from
# GlobalMatrix rather than looping per-ligand.
echo ""
echo "==================== 4_Hole2 ================================="

HOLE2_DIR="$BASE/4_Hole2"

if [[ ! -d "$HOLE2_DIR" ]]; then
  echo "!! Skipping Hole2 stage (missing dir): $HOLE2_DIR"
elif ! bash "$HOLE2_DIR/check_hole2_deps.sh"; then
  echo "!! Skipping Hole2 stage: dependencies not available on this machine."
else
  run_in_dir "$HOLE2_DIR" \
    "$PYTHON_BIN build_hole2_pdbs.py --relaxed_dir $GM_ROOT/Relaxed --nonrelaxed_dir $GM_ROOT/Nonrelaxed --out_dir pdbs"

  run_in_dir "$HOLE2_DIR" "bash run_all_hole2.sh"
fi

echo ""
echo "✅ DONE: pipeline complete for: $BASE"