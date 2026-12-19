#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"
LOGS_DIR="../../results/${RECEPTOR}/${LIGAND_TYPE}/logs"
mkdir -p "$LOGS_DIR"
LOG="${LOGS_DIR}/prepare_ligand_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1
echo "=== Preparing Ligand (MOL2) for $RECEPTOR: $(date) ==="

# Only prepare the ligand matching the receptor name
mol2="${RECEPTOR}.mol2"

if [[ ! -f "$mol2" ]]; then
    echo "ERROR: $mol2 not found in $(pwd)"
    exit 1
fi

echo ""
echo ">>> Processing: $mol2 -> ${RECEPTOR}_${LIGAND_TYPE}.pdbqt"
mk_prepare_ligand.py -i "$mol2" -o "${RECEPTOR}_${LIGAND_TYPE}.pdbqt"

if [[ $? -eq 0 ]]; then
    echo "    Done: ${RECEPTOR}_${LIGAND_TYPE}.pdbqt"
else
    echo "    FAILED: $mol2"
    exit 1
fi

echo ""
echo "=== Ligand preparation complete: $(date) ==="