import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import re
import sys
import os

# ============================================================
#   EDIT THIS BEFORE EACH RUN
# ============================================================
RECEPTOR = "benidipine"
# ============================================================

neutral_csv = f"results/{RECEPTOR}/neutral/docking_scores.csv"
cation_csv  = f"results/{RECEPTOR}/cation/docking_scores.csv"
output_csv  = f"results/{RECEPTOR}/cation_vs_neutral.csv"
output_png  = f"results/{RECEPTOR}/cation_vs_neutral.png"

# ── Load and validate ────────────────────────────────────────
for path in [neutral_csv, cation_csv]:
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run parse_vina_scores.sh for both ligand types first.")
        sys.exit(1)

neutral = pd.read_csv(neutral_csv)
cation  = pd.read_csv(cation_csv)

# ── Merge and calculate difference ──────────────────────────
# Difference = cation - neutral
# Negative → cation binds more strongly → bar goes left
# Positive → neutral binds more strongly → bar goes right
df = pd.merge(neutral, cation, on="pdb_name", suffixes=("_neutral", "_cation"))
df["difference"] = df["best_score_kcal_mol_cation"] - df["best_score_kcal_mol_neutral"]

# ── Parse PDB name into mutation / responsive / replicate ───
def parse_pdb_name(name):
    m = re.match(r"^(.+?)_(NR|R)_(R\d+)", name)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return name, "crystal", ""

df[["mutation", "responsive", "replicate"]] = pd.DataFrame(
    df["pdb_name"].apply(parse_pdb_name).tolist(), index=df.index
)

# ── Sort: crystal first, then mutation, then replicate ──────
df["sort_key"] = df["responsive"].apply(lambda x: 0 if x == "crystal" else 1)
df = df.sort_values(["sort_key", "mutation", "replicate"])

# ── Save comparison CSV ──────────────────────────────────────
df[["pdb_name", "best_score_kcal_mol_neutral", "best_score_kcal_mol_cation", "difference"]].to_csv(
    output_csv, index=False
)
print(f"Comparison CSV saved to {output_csv}")
print(df[["pdb_name", "best_score_kcal_mol_neutral", "best_score_kcal_mol_cation", "difference"]].to_string(index=False))

# ── Color by R/NR/crystal + shade by replicate ──────────────
color_map = {
    ("R",       "R1"): "#1565C0",   # dark blue
    ("R",       "R2"): "#2196F3",   # mid blue
    ("R",       "R3"): "#90CAF9",   # light blue
    ("NR",      "R1"): "#B71C1C",   # dark red
    ("NR",      "R2"): "#F44336",   # mid red
    ("NR",      "R3"): "#EF9A9A",   # light red
    ("crystal", ""):   "#9C27B0",   # purple
}

def get_color(row):
    return color_map.get((row["responsive"], row["replicate"]), "#9C27B0")

colors = df.apply(get_color, axis=1)



# ── Plot ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.45)))

ax.barh(
    df["pdb_name"],
    df["difference"],
    color=colors,
    edgecolor="white",
    linewidth=0.5
)

# Annotate values just outside the tip of each bar, direction depends on sign
for i, val in enumerate(df["difference"]):
    if val < 0:
        ax.text(val - 0.02, i, f"{val:+.3f}", va="center", ha="right",
                fontsize=8, color="#333333", fontweight="bold")
    else:
        ax.text(val + 0.02, i, f"{val:+.3f}", va="center", ha="left",
                fontsize=8, color="#333333", fontweight="bold")

# Extend x-axis on both sides to give text room
xmin, xmax = ax.get_xlim()
ax.set_xlim(xmin - 0.3, xmax + 0.3)

# Center line
ax.axvline(0, color="black", linewidth=1.2)

# Side labels
xlim = ax.get_xlim()
ax.text(xlim[0], -0.9, "◀  Favors Cation",
        ha="left", va="top", fontsize=10, style="italic", color="#555555")
ax.text(xlim[1], -0.9, "Favors Neutral  ▶",
        ha="right", va="top", fontsize=10, style="italic", color="#555555")

ax.set_xlabel("Δ Score  (cation − neutral)  kcal/mol", fontsize=11)
ax.set_title(
    f"AutoDock Vina — {RECEPTOR.capitalize()}\nCation vs Neutral Binding Preference",
    fontsize=13, pad=20
)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.invert_yaxis()

legend_elements = [
    Patch(facecolor="#1565C0", label="Relaxed Rank 1"),
    Patch(facecolor="#2196F3", label="Relaxed Rank 2"),
    Patch(facecolor="#90CAF9", label="Relaxed Rank 3"),
    Patch(facecolor="#B71C1C", label="Non-Relaxed Rank 1"),
    Patch(facecolor="#F44336", label="Non-Relaxed Rank 2"),
    Patch(facecolor="#EF9A9A", label="Non-Relaxed Rank 3"),
    Patch(facecolor="#9C27B0", label="Experimental Structure"),
]
ax.legend(handles=legend_elements, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0, fontsize=9, frameon=True)

plt.tight_layout()
plt.savefig(output_png, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {output_png}")
plt.show()
