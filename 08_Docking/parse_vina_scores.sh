#!/bin/bash
# ============================================================
#   EDIT THESE BEFORE EACH RUN
# ============================================================
RECEPTOR="amiodarone"
LIGAND_TYPE="neutral"
# ============================================================

LOGS_DIR="results/${RECEPTOR}/${LIGAND_TYPE}/logs"
OUTPUT_CSV="results/${RECEPTOR}/${LIGAND_TYPE}/docking_scores.csv"

echo "=== Parsing Vina logs for $RECEPTOR ($LIGAND_TYPE) ==="
echo "    Looking in: $LOGS_DIR"

# Check log directory exists
if [[ ! -d "$LOGS_DIR" ]]; then
    echo "ERROR: Log directory not found: $LOGS_DIR"
    echo "       Are you running this from the AutoDock/ root directory?"
    exit 1
fi

# Check log files exist
shopt -s nullglob
log_files=("${LOGS_DIR}"/vina_*.log)
if [[ ${#log_files[@]} -eq 0 ]]; then
    echo "ERROR: No vina_*.log files found in $LOGS_DIR"
    exit 1
fi
echo "    Found ${#log_files[@]} log file(s)"

echo "pdb_name,best_score_kcal_mol" > "$OUTPUT_CSV"
pdb_name=""
count=0

for log in "${log_files[@]}"; do
    echo "    Parsing: $log"

    while IFS= read -r line; do

        # Match only lines starting with >>> Docking: and containing ->
        if [[ "$line" == ">>> Docking:"*"->"* ]]; then
            pdb_name="${line##*-> }"
            pdb_name="${pdb_name## }"   # strip leading space
            pdb_name="${pdb_name%% }"   # strip trailing space
        fi

        # Match mode 1 score line: "   1       -9.208          0          0"
        if [[ -n "$pdb_name" && "$line" =~ ^[[:space:]]+1[[:space:]]+(-[0-9]+\.[0-9]+) ]]; then
            best_score="${BASH_REMATCH[1]}"
            echo "${pdb_name},${best_score}" >> "$OUTPUT_CSV"
            (( count++ ))
            pdb_name=""
        fi

    done < "$log"
done

echo ""
echo "Done! Parsed $count docking results"
echo "Scores saved to $OUTPUT_CSV"
echo ""
cat "$OUTPUT_CSV"
