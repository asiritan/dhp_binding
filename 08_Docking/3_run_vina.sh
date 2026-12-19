#!/bin/bash
RECEPTOR="$1"
LIGAND_TYPE="$2"

RECEPTOR_DIR="receptors/${RECEPTOR}"
RESULTS_DIR="results/${RECEPTOR}/${LIGAND_TYPE}"
LOGS_DIR="${RESULTS_DIR}/logs"
LOG="${LOGS_DIR}/vina_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "${RESULTS_DIR}/pdbqt"

exec > >(tee -a "$LOG") 2>&1
echo "=== AutoDock Vina Run: $(date) ==="
echo "    Receptor:    $RECEPTOR"
echo "    Ligand type: $LIGAND_TYPE"

# Find the correct ligand pdbqt
if [[ "$LIGAND_TYPE" == "neutral" ]]; then
    ligand="ligands/neutral/${RECEPTOR}_ligand.pdbqt"
else
    ligand="ligands/cation/${RECEPTOR}_ligand_cat.pdbqt"
fi

if [[ ! -f "$ligand" ]]; then
    echo "ERROR: Ligand not found: $ligand"
    exit 1
fi

echo "    Ligand: $ligand"

# Dock against every pdbqt in the receptor directory
for receptor_pdbqt in "${RECEPTOR_DIR}"/*_receptor.pdbqt; do
    [[ ! -f "$receptor_pdbqt" ]] && continue

    pdb_name=$(basename "$receptor_pdbqt" _receptor.pdbqt)
    box_config="${RECEPTOR_DIR}/${pdb_name}_receptor.box.txt"
    out="${RESULTS_DIR}/pdbqt/${pdb_name}_out.pdbqt"

    if [[ ! -f "$box_config" ]]; then
        echo ""
        echo "  WARNING: No box config for $pdb_name, skipping"
        continue
    fi

    echo ""
    echo ">>> Docking: $ligand -> $pdb_name"
    vina --receptor "$receptor_pdbqt" \
         --ligand "$ligand" \
         --config "$box_config" \
         --exhaustiveness 32 \
         --out "$out"

    if [[ $? -eq 0 ]]; then
        echo "    Done: $out"
    else
        echo "    FAILED: $pdb_name"
    fi
done

echo ""
echo "=== Vina run complete: $(date) ==="