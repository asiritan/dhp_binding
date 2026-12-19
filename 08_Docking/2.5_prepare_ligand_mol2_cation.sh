#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"
LOGS_DIR="../../results/${RECEPTOR}/${LIGAND_TYPE}/logs"
mkdir -p "$LOGS_DIR"
LOG="${LOGS_DIR}/prepare_ligand_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1
echo "=== Preparing Ligand (MOL2) for $RECEPTOR: $(date) ==="

# Only prepare the ligand matching the receptor name
# cation files are named e.g. amiodarone_cat.mol2
mol2="${RECEPTOR}_cat.mol2"

if [[ ! -f "$mol2" ]]; then
    echo "ERROR: $mol2 not found in $(pwd)"
    exit 1
fi

echo ""
echo ">>> Processing: $mol2 -> ${RECEPTOR}_ligand_cat.pdbqt"
mk_prepare_ligand.py -i "$mol2" -o "${RECEPTOR}_ligand_cat.pdbqt"

if [[ $? -eq 0 ]]; then
    echo "    Done: ${RECEPTOR}_ligand_cat.pdbqt"
else
    echo "    FAILED: $mol2"
    exit 1
fi

echo ""
echo "=== Ligand preparation complete: $(date) ==="