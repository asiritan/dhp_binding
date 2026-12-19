import re
import os
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ============================================================
#   EDIT THESE BEFORE EACH RUN
# ============================================================
RECEPTOR    = "benidipine"
LIGAND_TYPE = "both"        # "neutral" | "cation" | "both"
RMSD_BOUND  = "lower"       # "lower" | "upper"

# Axis limits — set to None to auto-scale, or set fixed values
# to compare consistently across ligands
AFFINITY_YLIM = (None, None)   # e.g. (-15, 50)  for affinity y-axis
RMSD_XLIM     = (None, None)   # e.g. (0, 25)    for rmsd x-axis

# Threshold lines — set to None to hide, or a value to draw a reference line
# Vertical line on x-axis (RMSD cutoff) — poses to the LEFT are more consistent
RMSD_THRESHOLD    = None        # e.g. 2.0  — RMSD cutoff in Å
# Horizontal line on y-axis (affinity cutoff) — poses BELOW are stronger binders
AFFINITY_THRESHOLD = None       # e.g. -7.0 — affinity cutoff in kcal/mol
# ============================================================

# Output filename encodes receptor, ligand type, and rmsd bound choice
OUTPUT_PNG = f"results/{RECEPTOR}/scatter_{LIGAND_TYPE}_rmsd_{RMSD_BOUND}.png"

# ── Parse vina log into dataframe ───────────────────────────
def parse_vina_log(log_path, ligand_type_label):
    records = []
    pdb_name = ""
    in_table = False
    with open(log_path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">>> Docking:") and "->" in line:
                pdb_name = line.split("->")[-1].strip()
                in_table = False
            if "-----+------------" in line:
                in_table = True
                continue
            if in_table and pdb_name:
                m = re.match(
                    r"^\s+(\d+)\s+(-?[0-9]+\.?[0-9]*)\s+(-?[0-9]+\.?[0-9]*)\s+(-?[0-9]+\.?[0-9]*)",
                    line
                )
                if m:
                    records.append({
                        "pdb_name":    pdb_name,
                        "ligand_type": ligand_type_label,
                        "mode":        int(m.group(1)),
                        "affinity":    float(m.group(2)),
                        "rmsd_lb":     float(m.group(3)),
                        "rmsd_ub":     float(m.group(4)),
                    })
                elif line.strip() == "" or "Done:" in line:
                    in_table = False
    return pd.DataFrame(records)

def load_logs(receptor, ligand_type):
    frames = []
    types = ["neutral", "cation"] if ligand_type == "both" else [ligand_type]
    for lt in types:
        log_dir = f"results/{receptor}/{lt}/logs"
        if not os.path.isdir(log_dir):
            print(f"WARNING: Log directory not found: {log_dir}")
            continue
        logs = sorted(glob.glob(f"{log_dir}/vina_*.log"))
        if not logs:
            print(f"WARNING: No vina logs found in {log_dir}")
            continue
        for log in logs:
            df = parse_vina_log(log, lt)
            if not df.empty:
                frames.append(df)
    if not frames:
        print("ERROR: No log data found. Check your RECEPTOR and LIGAND_TYPE settings.")
        sys.exit(1)
    return pd.concat(frames, ignore_index=True)

# ── Parse PDB name ───────────────────────────────────────────
def parse_pdb_name(name):
    m = re.match(r"^(.+?)_(NR|R)_(R\d+)", name)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return name, "crystal", ""

# ── Color utilities ──────────────────────────────────────────
# Yellow Blue-Grey palette — 11 stops sampled from light cream to dark teal/navy
# Colors correspond to positions 1-11 in the Yellow Blue-Grey colormap
YELLOW_BLUE_GREY = [
    "#E8E4C9",  # 1  — light cream
    "#D4CEAB",  # 2  — warm grey-yellow
    "#BDB99A",  # 3  — tan
    "#A3A48E",  # 4  — grey-green
    "#8A9490",  # 5  — blue-grey
    "#6F8591",  # 6  — slate
    "#557690",  # 7  — steel blue
    "#3D6480",  # 8  — medium teal
    "#2A5070",  # 9  — dark teal
    "#183D5D",  # 10 — deep navy-teal
    "#082A4A",  # 11 — darkest navy
]
BASE_COLORS = YELLOW_BLUE_GREY

def shade(hex_color, factor):
    """Blend hex_color toward white. factor=1.0 is full color, 0.0 is white."""
    hex_color = hex_color.lstrip("#")
    r, g, b = [int(hex_color[i:i+2], 16) for i in (0, 2, 4)]
    r = int(r + (255 - r) * (1 - factor))
    g = int(g + (255 - g) * (1 - factor))
    b = int(b + (255 - b) * (1 - factor))
    return f"#{r:02x}{g:02x}{b:02x}"

def get_point_color(mutation, mutation_colors):
    """All replicates and modes share the same base mutation color."""
    return mutation_colors[mutation]

# ── Marker style by ligand type ──────────────────────────────
MARKER_MAP = {"neutral": "o", "cation": "^", "crystal": "D"}

# ── Load data ────────────────────────────────────────────────
print(f"Loading logs for {RECEPTOR} ({LIGAND_TYPE})...")
df = load_logs(RECEPTOR, LIGAND_TYPE)
print(f"Loaded {len(df)} mode records across {df['pdb_name'].nunique()} receptor variants")

parsed = df["pdb_name"].apply(parse_pdb_name)
df["mutation"]   = parsed.apply(lambda x: x[0])
df["responsive"] = parsed.apply(lambda x: x[1])
df["replicate"]  = parsed.apply(lambda x: x[2])

mutations = sorted(df["mutation"].unique())
mutation_colors = {m: BASE_COLORS[i % len(BASE_COLORS)] for i, m in enumerate(mutations)}

df["color"]  = df.apply(lambda r: get_point_color(r["mutation"], mutation_colors), axis=1)
df["marker"] = df["ligand_type"].map(MARKER_MAP).fillna("o")

# ── Plot ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 8))

# Select rmsd column based on RMSD_BOUND setting
if RMSD_BOUND == "upper":
    rmsd_col   = "rmsd_ub"
    rmsd_label = "RMSD Upper Bound (Å)"
else:
    rmsd_col   = "rmsd_lb"
    rmsd_label = "RMSD Lower Bound (Å)"

for _, row in df.iterrows():
    ax.scatter(row[rmsd_col], row["affinity"],
               color=row["color"], marker=row["marker"],
               s=40, alpha=0.8, edgecolors="none")

# ── Apply axis limits ────────────────────────────────────────
if AFFINITY_YLIM != (None, None):
    ax.set_ylim(*AFFINITY_YLIM)
if RMSD_XLIM != (None, None):
    ax.set_xlim(*RMSD_XLIM)

# ── Labels and title ─────────────────────────────────────────
ligand_label = LIGAND_TYPE.capitalize() if LIGAND_TYPE != "both" else "Neutral + Cation"
ax.set_ylabel("Affinity (kcal/mol)", fontsize=11)
ax.set_xlabel(rmsd_label, fontsize=11)
ax.set_title(
    f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label})\n"
    f"All Docking Modes: Affinity vs {rmsd_label}",
    fontsize=13, pad=12
)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

# ── Threshold lines ──────────────────────────────────────────
if RMSD_THRESHOLD is not None:
    ax.axvline(RMSD_THRESHOLD, color="#333333", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.text(RMSD_THRESHOLD + 0.1, ax.get_ylim()[1],
            f"RMSD = {RMSD_THRESHOLD} Å", fontsize=8,
            color="#333333", va="top", ha="left", style="italic")

if AFFINITY_THRESHOLD is not None:
    ax.axhline(AFFINITY_THRESHOLD, color="#1565C0", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.text(ax.get_xlim()[0] + 0.1, AFFINITY_THRESHOLD - 0.3,
            f"{AFFINITY_THRESHOLD} kcal/mol", fontsize=8,
            color="#1565C0", va="top", ha="left", style="italic")

# Shade the "best" quadrant if both thresholds are set
if RMSD_THRESHOLD is not None and AFFINITY_THRESHOLD is not None:
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.fill_betweenx([ylim[0], AFFINITY_THRESHOLD], xlim[0], RMSD_THRESHOLD,
                     color="#43A047", alpha=0.07)

# ── Legend ───────────────────────────────────────────────────
legend_elements = []

# Section: mutations
legend_elements.append(Line2D([0], [0], linestyle="none", label="— Mutations —", color="none"))
for mut in mutations:
    legend_elements.append(
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=mutation_colors[mut],
               markersize=9, label=mut)
    )



# Section: ligand type markers (only shown when LIGAND_TYPE == "both")
if LIGAND_TYPE == "both":
    legend_elements.append(Line2D([0], [0], linestyle="none", label="", color="none"))
    legend_elements.append(Line2D([0], [0], linestyle="none", label="— Ligand Type —", color="none"))
    legend_elements.append(
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666666",
               markersize=8, label="Neutral")
    )
    legend_elements.append(
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#666666",
               markersize=8, label="Cation")
    )

# Threshold legend entries
if RMSD_THRESHOLD is not None or AFFINITY_THRESHOLD is not None:
    legend_elements.append(Line2D([0], [0], linestyle="none", label="", color="none"))
    legend_elements.append(Line2D([0], [0], linestyle="none", label="— Thresholds —", color="none"))
if RMSD_THRESHOLD is not None:
    legend_elements.append(Line2D([0], [0], color="#333333", linewidth=1.2,
                                  linestyle="--", label=f"RMSD = {RMSD_THRESHOLD} Å"))
if AFFINITY_THRESHOLD is not None:
    legend_elements.append(Line2D([0], [0], color="#1565C0", linewidth=1.2,
                                  linestyle="--", label=f"Affinity = {AFFINITY_THRESHOLD} kcal/mol"))
if RMSD_THRESHOLD is not None and AFFINITY_THRESHOLD is not None:
    legend_elements.append(Line2D([0], [0], marker="s", color="w",
                                  markerfacecolor="#43A047", markersize=10,
                                  label="Best region"))

ax.legend(handles=legend_elements, loc="upper left",
           bbox_to_anchor=(1.01, 1), borderaxespad=0,
           fontsize=8, frameon=True, handletextpad=0.5)

os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {OUTPUT_PNG}")
plt.show()
