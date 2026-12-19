#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"
LOGS_DIR="../../results/${RECEPTOR}/${LIGAND_TYPE}/logs"
mkdir -p "$LOGS_DIR"
LOG="${LOGS_DIR}/prepare_ligand_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1
echo "=== Preparing Ligands (SDF): $(date) ==="

# Only prepare the ligand matching the receptor name
sdf="${RECEPTOR}.sdf"

if [[ ! -f "$sdf" ]]; then
    echo "ERROR: $sdf not found in $(pwd)"
    exit 1
fi

echo ""
echo ">>> Processing: $sdf -> ${RECEPTOR}_ligand.pdbqt"
mk_prepare_ligand.py -i "$sdf" -o "${RECEPTOR}_ligand.pdbqt"

if [[ $? -eq 0 ]]; then
    echo "    Done: ${RECEPTOR}_ligand.pdbqt"
else
    echo "    FAILED: $sdf"
    exit 1
fi

echo ""
echo "=== Ligand preparation complete: $(date) ==="