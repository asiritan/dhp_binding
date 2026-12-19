#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"

RESULTS_DIR="results/${RECEPTOR}/${LIGAND_TYPE}"
LOGS_DIR="${RESULTS_DIR}/logs"
LOG="${LOGS_DIR}/export_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "${RESULTS_DIR}/sdf"

exec > >(tee -a "$LOG") 2>&1
echo "=== Exporting Results: $(date) ==="
echo "    Receptor: $RECEPTOR ($LIGAND_TYPE)"

for pdbqt in "${RESULTS_DIR}/pdbqt/"*_out.pdbqt; do
    [[ ! -f "$pdbqt" ]] && continue
    pdb_name=$(basename "$pdbqt" _out.pdbqt)
    out="${RESULTS_DIR}/sdf/${pdb_name}.sdf"

    echo ""
    echo ">>> Exporting: $pdb_name"
    mk_export.py "$pdbqt" -s "$out"

    if [[ $? -eq 0 ]]; then
        echo "    Done: $out"
    else
        echo "    FAILED: $pdbqt"
    fi
done

echo ""
echo "=== Export complete: $(date) ==="