#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"
LOGS_DIR="../../results/${RECEPTOR}/${LIGAND_TYPE}/logs"
mkdir -p "$LOGS_DIR"
LOG="${LOGS_DIR}/prepare_receptor_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1
echo "=== Preparing Receptors: $(date) ==="

# Update PDB molecule code

for pdb in *.pdb; do
    base="${pdb%.pdb}"
    echo ""
    echo ">>> Processing: $pdb -> ${base}_receptor"

# Update box_center and names

    mk_prepare_receptor.py --read_pdb "$pdb" \
        -o "${base}_A1AC8_receptor" \
        -p -v -a \
        --box_size 20 20 20 \
        --box_center 167.02 164.75 154.09

    if [[ $? -eq 0 ]]; then
        echo "    Done: ${base}_receptor"
    else
        echo "    FAILED: $pdb"
    fi
done

echo ""
echo "=== Receptor preparation complete: $(date) ==="