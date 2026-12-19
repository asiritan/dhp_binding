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
RMSD_THRESHOLD     = None       # e.g. 2.0  — RMSD cutoff in Å
# Horizontal line on y-axis (affinity cutoff) — poses BELOW are stronger binders
AFFINITY_THRESHOLD = None       # e.g. -7.0 — affinity cutoff in kcal/mol

# Zoom plot — set ZOOM = True to produce a second plot with a custom axis range
# Useful for focusing on a region of interest without changing the main plot
ZOOM               = False
ZOOM_AFFINITY_YLIM = (None, None)  # e.g. (-12, -6)
ZOOM_RMSD_XLIM     = (None, None)  # e.g. (0, 5)

# Mutation zoom — set ZOOM_MUTATIONS to a list of 1-3 mutation names to isolate them
# e.g. ["WT", "G402S", "I1186T"] — set to None or [] to disable
ZOOM_MUTATIONS = None   # e.g. ["WT", "G402S"]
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
# One base color per mutation — extend list if you have more than 10 mutations
BASE_COLORS = [
    "#E53935",  # red
    "#8E24AA",  # purple
    "#1E88E5",  # blue
    "#00897B",  # teal
    "#F4511E",  # deep orange
    "#6D4C41",  # brown
    "#039BE5",  # light blue
    "#43A047",  # green
    "#FFB300",  # amber
    "#D81B60",  # pink
]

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

# ── Zoom plot ────────────────────────────────────────────────
if ZOOM:
    fig2, ax2 = plt.subplots(figsize=(13, 8))

    for _, row in df.iterrows():
        ax2.scatter(row[rmsd_col], row["affinity"],
                    color=row["color"], marker=row["marker"],
                    s=40, alpha=0.8, edgecolors="none")

    # Apply zoom limits
    if ZOOM_AFFINITY_YLIM != (None, None):
        ax2.set_ylim(*ZOOM_AFFINITY_YLIM)
    if ZOOM_RMSD_XLIM != (None, None):
        ax2.set_xlim(*ZOOM_RMSD_XLIM)

    ax2.set_ylabel("Affinity (kcal/mol)", fontsize=11)
    ax2.set_xlabel(rmsd_label, fontsize=11)
    ax2.set_title(
        f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label})\n"
        f"All Docking Modes: Affinity vs {rmsd_label}  [Zoomed]",
        fontsize=13, pad=12
    )
    ax2.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Repeat threshold lines on zoom plot
    if RMSD_THRESHOLD is not None:
        ax2.axvline(RMSD_THRESHOLD, color="#333333", linewidth=1.2, linestyle="--", alpha=0.7)
        ax2.text(RMSD_THRESHOLD + 0.05, ax2.get_ylim()[1],
                 f"RMSD = {RMSD_THRESHOLD} Å", fontsize=8,
                 color="#333333", va="top", ha="left", style="italic")

    if AFFINITY_THRESHOLD is not None:
        ax2.axhline(AFFINITY_THRESHOLD, color="#1565C0", linewidth=1.2, linestyle="--", alpha=0.7)
        ax2.text(ax2.get_xlim()[0] + 0.05, AFFINITY_THRESHOLD - 0.3,
                 f"{AFFINITY_THRESHOLD} kcal/mol", fontsize=8,
                 color="#1565C0", va="top", ha="left", style="italic")

    if RMSD_THRESHOLD is not None and AFFINITY_THRESHOLD is not None:
        xlim2 = ax2.get_xlim()
        ylim2 = ax2.get_ylim()
        ax2.fill_betweenx([ylim2[0], AFFINITY_THRESHOLD], xlim2[0], RMSD_THRESHOLD,
                          color="#43A047", alpha=0.07)

    ax2.legend(handles=legend_elements, loc="upper left",
               bbox_to_anchor=(1.01, 1), borderaxespad=0,
               fontsize=8, frameon=True, handletextpad=0.5)

    OUTPUT_ZOOM = OUTPUT_PNG.replace(".png", "_zoom.png")
    plt.tight_layout()
    plt.savefig(OUTPUT_ZOOM, dpi=150, bbox_inches="tight")
    print(f"Zoom plot saved to {OUTPUT_ZOOM}")
    plt.show()

# ── Mutation zoom plot ───────────────────────────────────────
if ZOOM_MUTATIONS:
    mut_filter = [m.strip() for m in ZOOM_MUTATIONS]
    df_mut = df[df["mutation"].isin(mut_filter)]

    if df_mut.empty:
        print(f"WARNING: No data found for mutations: {mut_filter}")
    else:
        fig3, ax3 = plt.subplots(figsize=(13, 8))

        for _, row in df_mut.iterrows():
            ax3.scatter(row[rmsd_col], row["affinity"],
                        color=row["color"], marker=row["marker"],
                        s=50, alpha=0.85, edgecolors="none")

        # Apply zoom limits if set, otherwise auto-scale to filtered data
        if ZOOM_AFFINITY_YLIM != (None, None):
            ax3.set_ylim(*ZOOM_AFFINITY_YLIM)
        if ZOOM_RMSD_XLIM != (None, None):
            ax3.set_xlim(*ZOOM_RMSD_XLIM)

        ax3.set_ylabel("Affinity (kcal/mol)", fontsize=11)
        ax3.set_xlabel(rmsd_label, fontsize=11)
        mut_label = ", ".join(mut_filter)
        ax3.set_title(
            f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label})\n"
            f"Mutations: {mut_label}",
            fontsize=13, pad=12
        )
        ax3.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax3.yaxis.set_minor_locator(ticker.AutoMinorLocator())

        # Threshold lines
        if RMSD_THRESHOLD is not None:
            ax3.axvline(RMSD_THRESHOLD, color="#333333", linewidth=1.2,
                        linestyle="--", alpha=0.7)
            ax3.text(RMSD_THRESHOLD + 0.05, ax3.get_ylim()[1],
                     f"RMSD = {RMSD_THRESHOLD} Å", fontsize=8,
                     color="#333333", va="top", ha="left", style="italic")

        if AFFINITY_THRESHOLD is not None:
            ax3.axhline(AFFINITY_THRESHOLD, color="#1565C0", linewidth=1.2,
                        linestyle="--", alpha=0.7)
            ax3.text(ax3.get_xlim()[0] + 0.05, AFFINITY_THRESHOLD - 0.3,
                     f"{AFFINITY_THRESHOLD} kcal/mol", fontsize=8,
                     color="#1565C0", va="top", ha="left", style="italic")

        if RMSD_THRESHOLD is not None and AFFINITY_THRESHOLD is not None:
            xlim3 = ax3.get_xlim()
            ylim3 = ax3.get_ylim()
            ax3.fill_betweenx([ylim3[0], AFFINITY_THRESHOLD], xlim3[0], RMSD_THRESHOLD,
                              color="#43A047", alpha=0.07)

        # Filtered legend — only show selected mutations
        legend_mut = []
        legend_mut.append(Line2D([0], [0], linestyle="none", label="— Mutations —", color="none"))
        for mut in mut_filter:
            if mut in mutation_colors:
                legend_mut.append(
                    Line2D([0], [0], marker="o", color="w",
                           markerfacecolor=mutation_colors[mut],
                           markersize=9, label=mut)
                )
        if LIGAND_TYPE == "both":
            legend_mut.append(Line2D([0], [0], linestyle="none", label="", color="none"))
            legend_mut.append(Line2D([0], [0], linestyle="none", label="— Ligand Type —", color="none"))
            legend_mut.append(Line2D([0], [0], marker="o", color="w",
                                     markerfacecolor="#666666", markersize=8, label="Neutral"))
            legend_mut.append(Line2D([0], [0], marker="^", color="w",
                                     markerfacecolor="#666666", markersize=8, label="Cation"))
        if RMSD_THRESHOLD is not None or AFFINITY_THRESHOLD is not None:
            legend_mut.append(Line2D([0], [0], linestyle="none", label="", color="none"))
            legend_mut.append(Line2D([0], [0], linestyle="none", label="— Thresholds —", color="none"))
        if RMSD_THRESHOLD is not None:
            legend_mut.append(Line2D([0], [0], color="#333333", linewidth=1.2,
                                     linestyle="--", label=f"RMSD = {RMSD_THRESHOLD} Å"))
        if AFFINITY_THRESHOLD is not None:
            legend_mut.append(Line2D([0], [0], color="#1565C0", linewidth=1.2,
                                     linestyle="--", label=f"Affinity = {AFFINITY_THRESHOLD} kcal/mol"))
        if RMSD_THRESHOLD is not None and AFFINITY_THRESHOLD is not None:
            legend_mut.append(Line2D([0], [0], marker="s", color="w",
                                     markerfacecolor="#43A047", markersize=10, label="Best region"))

        ax3.legend(handles=legend_mut, loc="upper left",
                   bbox_to_anchor=(1.01, 1), borderaxespad=0,
                   fontsize=8, frameon=True, handletextpad=0.5)

        mut_suffix = "_".join(mut_filter)
        OUTPUT_MUT = OUTPUT_PNG.replace(".png", f"_zoom_{mut_suffix}.png")
        plt.tight_layout()
        plt.savefig(OUTPUT_MUT, dpi=150, bbox_inches="tight")
        print(f"Mutation zoom plot saved to {OUTPUT_MUT}")
        plt.show()
