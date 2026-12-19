import re
import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

# ============================================================
#   EDIT THESE BEFORE EACH RUN
# ============================================================
RECEPTOR    = "benidipine"
LIGAND_TYPE = "cation"       # "neutral" | "cation" | "both"

# Y-axis limits — set to None to auto-scale
AFFINITY_YLIM = (None, None)  # e.g. (-12, -6)

# Affinity threshold — draws a horizontal reference line
AFFINITY_THRESHOLD = None     # e.g. -7.0

# Mutation zoom — show only specific mutations (None = all)
ZOOM_MUTATIONS = None         # e.g. ["WT", "G402S", "I1186T"]

# Replicate zoom — show only specific replicates (None = all R1–R3)
ZOOM_REPLICATES = ["R1"]        # e.g. ["R1"] | ["R1", "R2"] | None

# Crystal structure marker — single shape used for all crystal structures.
# Common choices: "D" diamond, "P" plus-filled, "h" hexagon, "*" star, "X" x-filled
CRYSTAL_MARKER = "D"

# KDE bandwidth — controls violin smoothness
KDE_BW = 0.3

# Random seed for jitter reproducibility
JITTER_SEED = 42
# ============================================================

# Normalize ZOOM_REPLICATES — accept bare string or list
if isinstance(ZOOM_REPLICATES, str):
    ZOOM_REPLICATES = [ZOOM_REPLICATES]

OUTPUT_PNG = f"results/{RECEPTOR}/violin_{LIGAND_TYPE}.png"
if ZOOM_MUTATIONS:
    suffix = "_".join(ZOOM_MUTATIONS)
    OUTPUT_PNG = f"results/{RECEPTOR}/violin_{LIGAND_TYPE}_zoom_{suffix}.png"
if ZOOM_REPLICATES:
    rep_suffix = "_".join(ZOOM_REPLICATES)
    base, ext = os.path.splitext(OUTPUT_PNG)
    OUTPUT_PNG = f"{base}_{rep_suffix}{ext}"

# ── Parse vina log ───────────────────────────────────────────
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
            parsed = parse_vina_log(log, lt)
            if not parsed.empty:
                frames.append(parsed)
    if not frames:
        print("ERROR: No log data found.")
        sys.exit(1)
    return pd.concat(frames, ignore_index=True)

# ── Parse PDB name ───────────────────────────────────────────
def parse_pdb_name(name):
    # Mutant structures: MUTATION_R/NR_Rn
    m = re.match(r"^(.+?)_(NR|R)_(R\d+)", name)
    if m:
        return m.group(1), m.group(2), m.group(3)
    # Crystal structures: keep only the first 4-character PDB code
    # Handles names like "8HMA", "8HMA_chain_A", "8hma_receptor", etc.
    pdb_code = re.match(r"^([A-Za-z0-9]{4})", name)
    if pdb_code:
        return pdb_code.group(1).upper(), "crystal", ""
    return name, "crystal", ""

# ── Color utilities ──────────────────────────────────────────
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
    "#546E7A",  # blue-grey
]

RANK_SHADE       = {"R1": 1.0, "R2": 0.75, "R3": 0.5, "": 1.0}
REPLICATE_MARKER = {"R1": "o", "R2": "s",  "R3": "^", "": "D"}

def shade(hex_color, factor):
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) for i in (0, 2, 4)]
    r = int(r + (255 - r) * (1 - factor))
    g = int(g + (255 - g) * (1 - factor))
    b = int(b + (255 - b) * (1 - factor))
    return f"#{r:02x}{g:02x}{b:02x}"

# ── Load and prepare data ────────────────────────────────────
print(f"Loading logs for {RECEPTOR} ({LIGAND_TYPE})...")
df = load_logs(RECEPTOR, LIGAND_TYPE)
print(f"Loaded {len(df)} mode records")

df["affinity"] = pd.to_numeric(df["affinity"], errors="coerce")
df = df.dropna(subset=["affinity"])

parsed = df["pdb_name"].apply(parse_pdb_name)
df["mutation"]   = parsed.apply(lambda x: x[0])
df["responsive"] = parsed.apply(lambda x: x[1])
df["replicate"]  = parsed.apply(lambda x: x[2])

# Keep crystal structures and Responsive (R) replicates only
df = df[df["responsive"].isin(["R", "crystal"])]

# Filter replicates if ZOOM_REPLICATES is set
# Crystal rows have replicate == "" so they are always kept
if ZOOM_REPLICATES:
    df = df[df["replicate"].isin(ZOOM_REPLICATES) | (df["responsive"] == "crystal")]
    if df[df["responsive"] == "R"].empty:
        print(f"ERROR: No replicate data found for: {ZOOM_REPLICATES}")
        sys.exit(1)

if ZOOM_MUTATIONS:
    df = df[df["mutation"].isin(ZOOM_MUTATIONS)]
    if df.empty:
        print(f"ERROR: No data found for mutations: {ZOOM_MUTATIONS}")
        sys.exit(1)

# Crystal structures first, then mutations alphabetically
crystal_muts  = sorted(df[df["responsive"] == "crystal"]["mutation"].unique())
other_muts    = sorted(df[df["responsive"] == "R"]["mutation"].unique())
mutations     = crystal_muts + other_muts
mut_colors    = {m: BASE_COLORS[i % len(BASE_COLORS)] for i, m in enumerate(mutations)}
mut_positions = {m: i for i, m in enumerate(mutations)}

# Replicates actually present in this run (for legend)
present_replicates = sorted(df[df["responsive"] == "R"]["replicate"].unique())

print(f"Mutations: {mutations}")
print(f"Replicates shown: {present_replicates if present_replicates else 'none'}")

# ── Plot ─────────────────────────────────────────────────────
rng = np.random.default_rng(JITTER_SEED)
fig, ax = plt.subplots(figsize=(max(14, len(mutations) * 1.5), 8))

VIOLIN_WIDTH = 0.6

# Draw KDE violin per mutation
for mut in mutations:
    sub   = df[df["mutation"] == mut]["affinity"].values
    pos   = mut_positions[mut]
    color = mut_colors[mut]

    if len(sub) < 2:
        continue

    y_min, y_max = sub.min(), sub.max()
    pad     = max((y_max - y_min) * 0.3, 0.2)
    y_range = np.linspace(y_min - pad, y_max + pad, 400)

    kde      = gaussian_kde(sub, bw_method=KDE_BW)
    kde_vals = kde(y_range)
    kde_vals = kde_vals / kde_vals.max() * (VIOLIN_WIDTH / 2)

    ax.fill_betweenx(y_range, pos - kde_vals, pos + kde_vals,
                     alpha=0.2, color=color, linewidth=0)
    ax.plot(pos - kde_vals, y_range, color=color, linewidth=1.0, alpha=0.5)
    ax.plot(pos + kde_vals, y_range, color=color, linewidth=1.0, alpha=0.5)

    median = np.median(sub)
    half_w = min(kde(np.array([median]))[0] / kde_vals.max() * (VIOLIN_WIDTH / 2) * 0.4, 0.4)
    ax.hlines(median, pos - half_w, pos + half_w,
              color=color, linewidth=1.2, alpha=0.4, zorder=3)

# Draw dots — crystal on top, then R1, then R2/R3 underneath
for pass_label in ["replicate_bg", "replicate_r1", "crystal"]:
    for _, row in df.iterrows():
        mut        = row["mutation"]
        pos        = mut_positions[mut]
        repl       = row["replicate"]
        responsive = row["responsive"]

        if pass_label == "crystal" and responsive != "crystal":
            continue
        if pass_label == "replicate_r1" and (responsive != "R" or repl != "R1"):
            continue
        if pass_label == "replicate_bg" and (responsive != "R" or repl == "R1"):
            continue

        jitter = rng.uniform(-0.12, 0.12)

        if responsive == "crystal":
            marker    = CRYSTAL_MARKER
            dot_color = mut_colors[mut]
            size      = 100
            edge      = "none"
            edge_w    = 0.0
            alpha     = 1.0
            zorder    = 6
        else:
            dot_color = shade(mut_colors[mut], RANK_SHADE.get(repl, 1.0))
            marker    = REPLICATE_MARKER.get(repl, "o")
            size      = 60 if repl == "R1" else 40
            edge      = "black" if repl == "R1" else "none"
            edge_w    = 0.8
            alpha     = 0.85
            zorder    = 5 if repl == "R1" else 4

        ax.scatter(pos + jitter, row["affinity"],
                   color=dot_color, marker=marker, s=size,
                   alpha=alpha, edgecolors=edge,
                   linewidths=edge_w, zorder=zorder)

# Separator between crystal and mutants
if crystal_muts and other_muts:
    sep = len(crystal_muts) - 0.5
    ax.axvline(sep, color="#aaaaaa", linewidth=1.0, linestyle="--", alpha=0.6)

# ── Axis formatting ──────────────────────────────────────────
ax.set_xticks(range(len(mutations)))
ax.set_xticklabels(mutations, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("Docking Score (kcal/mol)", fontsize=11)

ligand_label = LIGAND_TYPE.capitalize() if LIGAND_TYPE != "both" else "Neutral + Cation"
rep_label    = f"  ·  Replicates: {', '.join(ZOOM_REPLICATES)}" if ZOOM_REPLICATES else ""
ax.set_title(
    f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label}){rep_label}\n"
    f"All Docking Modes per Mutation",
    fontsize=13, pad=12
)
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

if AFFINITY_YLIM != (None, None):
    ax.set_ylim(*AFFINITY_YLIM)

if AFFINITY_THRESHOLD is not None:
    ax.axhline(AFFINITY_THRESHOLD, color="#1565C0", linewidth=1.2,
               linestyle="--", alpha=0.7)
    ax.text(ax.get_xlim()[1], AFFINITY_THRESHOLD - 0.05,
            f"{AFFINITY_THRESHOLD} kcal/mol", fontsize=8,
            color="#1565C0", va="top", ha="right", style="italic")

# ── Legend ───────────────────────────────────────────────────
legend_elements = []

# Crystal structures — single grayscale entry for the shared marker shape
if crystal_muts:
    legend_elements.append(
        Line2D([0], [0], marker=CRYSTAL_MARKER, color="w",
               markerfacecolor="#888888", markeredgecolor="none",
               markersize=9, label="Experimental structure")
    )

# Replicate section (only replicates actually plotted)
if present_replicates:
    rep_labels = {
        "R1": ("o", "#555555", "black", 9, "AF2 Rank 1 Model"),
        "R2": ("s", "#888888", "none",  8, "AF2 Rank 2 Model"),
        "R3": ("^", "#aaaaaa", "none",  8, "AF2 Rank 3 Model"),
    }
    for r in ["R1", "R2", "R3"]:
        if r in present_replicates:
            mk, fc, ec, sz, lbl = rep_labels[r]
            legend_elements.append(
                Line2D([0], [0], marker=mk, color="w",
                       markerfacecolor=fc, markeredgecolor=ec,
                       markeredgewidth=0.8, markersize=sz, label=lbl)
            )

if AFFINITY_THRESHOLD is not None:
    legend_elements += [
        Line2D([0], [0], linestyle="none", label="", color="none"),
        Line2D([0], [0], color="#1565C0", linewidth=1.2,
               linestyle="--", label=f"Threshold: {AFFINITY_THRESHOLD} kcal/mol"),
    ]

ax.legend(handles=legend_elements, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0,
          fontsize=8, frameon=True, handletextpad=0.5)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {OUTPUT_PNG}")
plt.show()
