import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import re
import sys
import os

# ============================================================
#   EDIT THESE BEFORE EACH RUN
# ============================================================
RECEPTOR    = "benidipine"
LIGAND_TYPE = "neutral"     # neutral | cation
# ============================================================

csv_path    = f"results/{RECEPTOR}/{LIGAND_TYPE}/docking_scores.csv"
output_path = f"results/{RECEPTOR}/{LIGAND_TYPE}/docking_scores.png"

if not os.path.exists(csv_path):
    print(f"ERROR: {csv_path} not found. Run parse_vina_scores.sh first.")
    sys.exit(1)

df = pd.read_csv(csv_path)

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
fig, ax = plt.subplots(figsize=(14, max(6, len(df) * 0.45)))

ax.barh(
    df["pdb_name"],
    df["best_score_kcal_mol"],
    color=colors,
    edgecolor="white",
    linewidth=0.5
)

# Annotate scores just outside the tip of each bar
for i, score in enumerate(df["best_score_kcal_mol"]):
    ax.text(score - 0.05, i, f"{score:.3f}",
            va="center", ha="right", fontsize=8, color="#333333", fontweight="bold")

# Extend x-axis based on data range so text never goes out of bounds
data_min = df["best_score_kcal_mol"].min()
data_max = df["best_score_kcal_mol"].max()
data_range = data_max - data_min
ax.set_xlim(data_min - data_range * 0.15, data_max + data_range * 0.05)

ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_xlabel("Best Docking Score (kcal/mol)", fontsize=12)
ax.set_title(
    f"AutoDock Vina — {RECEPTOR.capitalize()} ({LIGAND_TYPE.capitalize()})\n"
    f"Best Binding Scores per Receptor Variant",
    fontsize=14, pad=15
)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.set_ylim(len(df) - 0.5, -0.5)  # lock y to exact bar count, invert_yaxis not needed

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
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to {output_path}")
plt.show()
