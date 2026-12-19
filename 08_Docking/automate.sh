#!/bin/bash

# ============================================================
#   EDIT THESE BEFORE EACH RUN
# ============================================================
RECEPTOR="amiodarone"       # amiodarone | benidipine | diltiazem | verapamil_1915 | verapamil_1916
LIGAND_TYPE="cation"       # neutral (sdf) | cation (mol2)
SKIP_RECEPTOR_PREP=true
# ============================================================

RECEPTOR_DIR="receptors/${RECEPTOR}"
RESULTS_DIR="results/${RECEPTOR}/${LIGAND_TYPE}"
LOGS_DIR="${RESULTS_DIR}/logs"

mkdir -p "$LOGS_DIR"
mkdir -p "${RESULTS_DIR}/pdbqt"
mkdir -p "${RESULTS_DIR}/sdf"

echo ""
echo "========================================"
echo "   AutoDock Vina - Full Pipeline"
echo "   Receptor:  $RECEPTOR"
echo "   Ligand:    $RECEPTOR ($LIGAND_TYPE)"
echo "   Results:   $RESULTS_DIR"
echo "   $(date)"
echo "========================================"

echo ""
if [[ "$SKIP_RECEPTOR_PREP" == false ]]; then
    echo "[1/4] Preparing receptor: $RECEPTOR..."
    (cd "$RECEPTOR_DIR" && bash 1_prepare_receptor.sh "$RECEPTOR" "$LIGAND_TYPE")
    echo "      Receptor ready."
else
    echo "[1/4] Skipping receptor preparation (already prepared)"
fi

echo ""
echo "[2/4] Preparing ligand: $RECEPTOR ($LIGAND_TYPE)..."
if [[ "$LIGAND_TYPE" == "neutral" ]]; then
    (cd "ligands/neutral" && bash 2_prepare_ligand_sdf.sh "$RECEPTOR" "$LIGAND_TYPE")
else
    (cd "ligands/cation" && bash 2.5_prepare_ligand_mol2.sh "$RECEPTOR" "$LIGAND_TYPE")
fi
echo "      Ligand ready."

echo ""
echo "[3/4] Running AutoDock Vina..."
bash 3_run_vina.sh "$RECEPTOR" "$LIGAND_TYPE"
echo "      Docking complete."

echo ""
echo "[4/4] Exporting results to SDF..."
bash 4_export_results.sh "$RECEPTOR" "$LIGAND_TYPE"
echo "      Export complete."

echo ""
echo "========================================"
echo "   Pipeline finished: $(date)"
echo "   Results: $RESULTS_DIR"
echo "   Logs:    $LOGS_DIR"
echo "========================================"
