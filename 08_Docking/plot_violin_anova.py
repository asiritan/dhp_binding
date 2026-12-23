import re
import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from itertools import combinations
from scipy.stats import gaussian_kde, f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ============================================================
#   EDIT THESE BEFORE EACH RUN
#   Fellowship figure: same mutant/AF2-model data as plot_violin.py,
#   but only 8FD7 & 8HMB experimental (crystal) structures are shown,
#   plus one-way ANOVA + Tukey HSD post-hoc grouping.
# ============================================================
RECEPTOR    = "benidipine"
LIGAND_TYPE = "neutral"       # "neutral" | "cation" | "both"

# Only these experimental (crystal) structures are shown — other
# crystal structures (e.g. 8HLP, 8WE6) are dropped. Mutant/AF2
# model data is unaffected by this filter.
CRYSTAL_STRUCTURES = ["8FD7", "8HMB"]

# Y-axis limits — set to None to auto-scale
AFFINITY_YLIM = (None, None)  # e.g. (-12, -6)

# Mutation zoom — show only specific mutations (None = all).
# Main-text Fig 6: restricted to the 5 systems actually carried into MD
# (matches plot_violin_SI.py's FOCUSED_AF2) -- G406R/T1056Y were screened
# early on but dropped from this manuscript's scope (see 3_Docking/README.md);
# crystal structures (8FD7, 8HMB) are always kept regardless of this filter.
ZOOM_MUTATIONS = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]

# Replicate zoom — show only specific replicates (None = all R1-R3)
ZOOM_REPLICATES = ["R1"]      # e.g. ["R1"] | ["R1", "R2"] | None

# Crystal structure marker
CRYSTAL_MARKER = "D"

# KDE bandwidth — controls violin smoothness
KDE_BW = 0.3

# Random seed for jitter reproducibility
JITTER_SEED = 42

# Significance threshold for ANOVA / Tukey HSD post-hoc
ALPHA = 0.05

# ── Fellowship-ready font sizes (bigger than the working-draft plot) ──
FONT_AXIS_LABEL = 24
FONT_TICK       = 20
FONT_TITLE      = 24
FONT_LEGEND     = 16
FONT_LETTER     = 15
FONT_HEADLINE_SIG = 24

# ── Median-line visibility ──────────────────────────────────
# The median line is drawn in the violin's own fill color, which makes it
# nearly invisible for pale palette entries (WT, 8HMB). Darken every median
# line toward black by MEDIAN_DARKEN_FACTOR; pale groups get an extra-dark
# override so the line reads clearly against their light fill.
MEDIAN_DARKEN_FACTOR   = 0.45
MEDIAN_DARKEN_OVERRIDE = {"WT": 0.12, "8HMB": 0.12}
MEDIAN_LINE_WIDTH = 2.4
MEDIAN_LINE_ALPHA = 0.95
# ============================================================

if isinstance(ZOOM_REPLICATES, str):
    ZOOM_REPLICATES = [ZOOM_REPLICATES]


def _replicate_label(zoom):
    """Clean filename label: None/[] -> 'R1-R3', one rank -> that rank,
    several -> '<first>-<last>' (matches the existing violin_neutral_R1_anova.png /
    _R2_ / _R3_ / _R1-R3_ naming already referenced by the manuscript figure
    manifest -- the raw str(list) used before this fix produced bracketed,
    quoted filenames like violin_neutral_['R1']_anova.png instead)."""
    if not zoom:
        return "R1-R3"
    if len(zoom) == 1:
        return zoom[0]
    return f"{zoom[0]}-{zoom[-1]}"


REPLICATE_LABEL = _replicate_label(ZOOM_REPLICATES)
OUTPUT_PNG  = f"results/{RECEPTOR}/violin_{LIGAND_TYPE}_{REPLICATE_LABEL}_anova.png"
OUTPUT_CSV  = f"results/{RECEPTOR}/violin_{LIGAND_TYPE}_{REPLICATE_LABEL}_anova.csv"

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
    pdb_code = re.match(r"^([A-Za-z0-9]{4})", name)
    if pdb_code:
        return pdb_code.group(1).upper(), "crystal", ""
    return name, "crystal", ""

# ── Color utilities ──────────────────────────────────────────
# Publication-wide mutant/system palette (matches combined_violin.py's
# MUTATION_COLORS and the manuscript's Fig. 6 color key in FIGURE_MANIFEST.md) --
# not the generic BASE_COLORS cycling this script used before 2026-12-19.
MUTATION_COLORS = {
    "WT":     "#E8DFC8",
    "E1135K": "#9ACD32",
    "G402S":  "#228B22",
    "I1186T": "#6E3678",
    "Q1060M": "#007A82",
    "8FD7":   "#808080",
    "8HMB":   "#BFBFBF",
}
# Fallback for any group outside the established palette (e.g. G406R/T1056Y,
# if ZOOM_MUTATIONS is widened back to the full AF2 screen).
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

def darken(hex_color, factor):
    """factor in [0, 1]: 0 -> black, 1 -> unchanged."""
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) for i in (0, 2, 4)]
    r, g, b = int(r * factor), int(g * factor), int(b * factor)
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

# Only keep the requested experimental (crystal) structures.
# Mutant/AF2 model ("R") rows are untouched by this filter.
df = df[(df["responsive"] == "R") | (df["mutation"].isin(CRYSTAL_STRUCTURES))]
if df[df["responsive"] == "crystal"].empty:
    print(f"ERROR: None of the requested crystal structures found: {CRYSTAL_STRUCTURES}")
    sys.exit(1)

# Filter replicates if ZOOM_REPLICATES is set
if ZOOM_REPLICATES:
    df = df[df["replicate"].isin(ZOOM_REPLICATES) | (df["responsive"] == "crystal")]
    if df[df["responsive"] == "R"].empty:
        print(f"ERROR: No replicate data found for: {ZOOM_REPLICATES}")
        sys.exit(1)

if ZOOM_MUTATIONS:
    df = df[df["mutation"].isin(ZOOM_MUTATIONS) | (df["responsive"] == "crystal")]
    if df.empty:
        print(f"ERROR: No data found for mutations: {ZOOM_MUTATIONS}")
        sys.exit(1)

# Crystal structures first (in the order given by CRYSTAL_STRUCTURES), then
# mutations in the manuscript's own canonical order (matches MUTATION_COLORS /
# combined_violin.py / the reference figure) -- not alphabetical, which would
# put WT last instead of first.
CANONICAL_MUTATION_ORDER = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
crystal_muts   = [s for s in CRYSTAL_STRUCTURES if s in df["mutation"].unique()]
present_muts   = set(df[df["responsive"] == "R"]["mutation"].unique())
other_muts     = [m for m in CANONICAL_MUTATION_ORDER if m in present_muts]
other_muts    += sorted(present_muts - set(other_muts))  # anything outside the canonical list (e.g. G406R/T1056Y)
mutations      = crystal_muts + other_muts
_fallback_i   = 0
mut_colors    = {}
for m in mutations:
    if m in MUTATION_COLORS:
        mut_colors[m] = MUTATION_COLORS[m]
    else:
        mut_colors[m] = BASE_COLORS[_fallback_i % len(BASE_COLORS)]
        _fallback_i += 1
mut_positions = {m: i for i, m in enumerate(mutations)}

present_replicates = sorted(df[df["responsive"] == "R"]["replicate"].unique())

print(f"Mutations: {mutations}")
print(f"Replicates shown: {present_replicates if present_replicates else 'none'}")

# ── Statistics: one-way ANOVA + Tukey HSD post-hoc ─────────────
stat_groups = [m for m in mutations if len(df[df["mutation"] == m]) >= 2]
group_values = {m: df[df["mutation"] == m]["affinity"].values for m in stat_groups}

anova_f, anova_p = f_oneway(*[group_values[m] for m in stat_groups])
print(f"\nOne-way ANOVA across {len(stat_groups)} groups: F = {anova_f:.3f}, p = {anova_p:.4g}")

stat_df = df[df["mutation"].isin(stat_groups)]
tukey = pairwise_tukeyhsd(endog=stat_df["affinity"].values,
                           groups=stat_df["mutation"].values, alpha=ALPHA)
print(tukey)

def p_to_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"

tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
tukey_df["stars"] = tukey_df["p-adj"].apply(p_to_stars)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
tukey_df.to_csv(OUTPUT_CSV, index=False)
print(f"Full pairwise Tukey HSD table saved to {OUTPUT_CSV}")

pairwise_nonsig = {}
pairwise_padj   = {}
for _, row in tukey_df.iterrows():
    key = frozenset((row["group1"], row["group2"]))
    pairwise_nonsig[key] = not bool(row["reject"])
    pairwise_padj[key]   = row["p-adj"]

# ── Compact letter display (Tukey HSD standard grouping) ────────
# Groups sharing a letter are NOT significantly different (alpha=ALPHA).
group_means = {m: np.mean(group_values[m]) for m in stat_groups}
order = sorted(stat_groups, key=lambda m: group_means[m])

letter_sets = []
for g in order:
    joined_any = False
    for s in letter_sets:
        if all(pairwise_nonsig.get(frozenset((g, m)), True) for m in s):
            s.add(g)
            joined_any = True
    if not joined_any:
        letter_sets.append({g})

letters_by_group = {m: [] for m in stat_groups}
for i, s in enumerate(letter_sets):
    letter = chr(ord("a") + i) if i < 26 else f"z{i}"
    for g in s:
        letters_by_group[g].append(letter)
letters_by_group = {m: "".join(sorted(ls)) for m, ls in letters_by_group.items()}

print("\nCompact letter display (groups sharing a letter are statistically similar):")
for m in mutations:
    if m in letters_by_group:
        print(f"  {m}: {letters_by_group[m]}")

# ── Plot ─────────────────────────────────────────────────────
rng = np.random.default_rng(JITTER_SEED)
fig, ax = plt.subplots(figsize=(max(14, len(mutations) * 1.6), 11))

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
    median_color = darken(color, MEDIAN_DARKEN_OVERRIDE.get(mut, MEDIAN_DARKEN_FACTOR))
    ax.hlines(median, pos - half_w, pos + half_w,
              color=median_color, linewidth=MEDIAN_LINE_WIDTH, alpha=MEDIAN_LINE_ALPHA,
              zorder=4)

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

# ── Significance annotations ────────────────────────────────────
overall_max = df["affinity"].max()
overall_min = df["affinity"].min()
span = overall_max - overall_min

group_max = {m: df[df["mutation"] == m]["affinity"].max() for m in stat_groups}

def fmt_p(p):
    return "p<0.0001" if p < 0.0001 else f"p={p:.3g}"

# Each CLD letter becomes a star COUNT instead of a letter + bracket: group
# 'a' (the first/lowest-mean group) -> "*", group 'b' -> "**", etc. Same
# number of stars above two violins = NOT significantly different; different
# counts = significantly different -- this also folds the old separate
# 8FD7-vs-8HMB headline bracket into the same uniform scheme (both crystal
# structures just end up sharing a star count, same as any other group pair).
# Within-group p-value:
#   - multi-member group -> the MIN pairwise p-value among its members
#     (the closest call within the group; all others are less significant)
#   - singleton group     -> the p-value vs its nearest-mean neighbor
#     (the comparison that makes it stand alone)
star_groups = []
for i, s in enumerate(letter_sets):
    stars = "*" * (i + 1)
    if len(s) >= 2:
        p_val = min(pairwise_padj[frozenset(pair)] for pair in combinations(s, 2))
    else:
        g = next(iter(s))
        by_distance = sorted((o for o in stat_groups if o != g),
                              key=lambda o: abs(group_means[o] - group_means[g]))
        blocker = next((o for o in by_distance
                        if not pairwise_nonsig.get(frozenset((g, o)), True)),
                       by_distance[0])
        p_val = pairwise_padj[frozenset((g, blocker))]
    members = [m for m in mutations if m in s]
    star_groups.append({"stars": stars, "members": members, "p_val": p_val})

# One asterisk annotation centered above each violin's own peak -- no
# brackets/connecting lines needed, since the star count itself encodes the
# grouping.
for sg in star_groups:
    for m in sg["members"]:
        y = group_max[m] + span * 0.05
        ax.text(mut_positions[m], y, sg["stars"], ha="center", va="bottom",
                fontsize=FONT_HEADLINE_SIG, fontweight="bold", color="#222222", zorder=8)

top_y = max(group_max[m] for m in stat_groups) + span * 0.18
ax.set_ylim(overall_min - span * 0.15, top_y)

# ── Axis formatting ──────────────────────────────────────────
ax.set_xticks(range(len(mutations)))
ax.set_xticklabels(mutations, rotation=35, ha="right", fontsize=FONT_TICK)
ax.tick_params(axis="y", labelsize=FONT_TICK)
ax.set_ylabel("Docking Score (kcal/mol)", fontsize=FONT_AXIS_LABEL)

ligand_label = LIGAND_TYPE.capitalize() if LIGAND_TYPE != "both" else "Neutral + Cation"
rank_label   = f"  ·  Rank: {', '.join(ZOOM_REPLICATES)}" if ZOOM_REPLICATES else ""
ax.set_title(
    f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label}){rank_label}",
    fontsize=FONT_TITLE, pad=16
)
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

if AFFINITY_YLIM != (None, None):
    ax.set_ylim(*AFFINITY_YLIM)

# ── Legend (marker key only — statistics live in the block below) ──────
legend_elements = []

if crystal_muts:
    legend_elements.append(
        Line2D([0], [0], marker=CRYSTAL_MARKER, color="w",
               markerfacecolor="#888888", markeredgecolor="none",
               markersize=11, label="Experimental structure")
    )

if present_replicates:
    rep_labels = {
        "R1": ("o", "#555555", "black", 11, "AF2 Rank 1 Model"),
        "R2": ("s", "#888888", "none",  10, "AF2 Rank 2 Model"),
        "R3": ("^", "#aaaaaa", "none",  10, "AF2 Rank 3 Model"),
    }
    for r in ["R1", "R2", "R3"]:
        if r in present_replicates:
            mk, fc, ec, sz, lbl = rep_labels[r]
            legend_elements.append(
                Line2D([0], [0], marker=mk, color="w",
                       markerfacecolor=fc, markeredgecolor=ec,
                       markeredgewidth=0.8, markersize=sz, label=lbl)
            )

ax.legend(handles=legend_elements, loc="upper left",
          bbox_to_anchor=(1.01, 1), borderaxespad=0,
          fontsize=FONT_LEGEND, frameon=True, handletextpad=0.5)

# ── Statistics block (bottom-center) ────────────────────────────
n_total    = len(stat_df)
df_between = len(stat_groups) - 1
df_within  = n_total - len(stat_groups)

pose_counts = {len(group_values[m]) for m in stat_groups}
if len(pose_counts) == 1:
    n_desc = f"n = {pose_counts.pop()} docking modes per group (single Vina run)"
else:
    n_desc = f"n = {min(pose_counts)}-{max(pose_counts)} docking modes per group (single Vina run)"

group_rows = [
    f"{sg['stars']:<8}{', '.join(sg['members'])}  (within-group min {fmt_p(sg['p_val'])})"
    for sg in sorted(star_groups, key=lambda sg: len(sg["stars"]))
]

stats_text = "\n".join([
    f"One-way ANOVA:  F({df_between}, {df_within}) = {anova_f:.2f},  p = {anova_p:.3g}"
    f"   |   Tukey HSD post-hoc (α = {ALPHA})",
    "Same number of asterisks = statistically similar (not significantly different);",
    "different numbers of asterisks = significantly different",
    f"Pose-level comparison: {n_desc}",
    *group_rows,
    f"Full pairwise Tukey HSD results: {OUTPUT_CSV}",
])
ax.text(0.5, -0.22, stats_text, transform=ax.transAxes,
        ha="center", va="top", fontsize=FONT_LEGEND, color="#333333", family="monospace")

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {OUTPUT_PNG}")
plt.show()
