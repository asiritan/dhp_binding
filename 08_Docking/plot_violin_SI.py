import re
import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from itertools import combinations
from scipy.stats import gaussian_kde, f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ============================================================
#   EDIT THESE BEFORE EACH RUN
#   Special-issue figures: experimental structures (8FD7, 8HMB) +
#   Rank 1 AlphaFold2 models. Two plots are produced per run:
#     1. "focused"  — WT, E1135K, G402S, I1186T, Q1060M
#     2. "allAF2"   — every AF2 model found in the logs
#   Each plot gets its own one-way ANOVA + Tukey HSD. Groups that are
#   statistically similar share the same number of asterisks.
# ============================================================
RECEPTOR    = "benidipine"
LIGAND_TYPES = ["cation", "neutral"]   # one set of figures per ligand type
LIGAND_TYPE  = None                     # set inside the loop below

CRYSTAL_STRUCTURES = ["8FD7", "8HMB"]            # shown first, in this order
FOCUSED_AF2        = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
FIRST_AF2          = "WT"                        # AF2 order: this one, then alphabetical

AF2_RANK = "R1"

# Y-axis limits — set to None to auto-scale
AFFINITY_YLIM = (None, None)  # e.g. (-12, -6)

KDE_BW         = 0.3
JITTER_SEED    = 42
ALPHA          = 0.05
DPI            = 300

# ── Fellowship-figure font sizes (kept from plot_violin_fellowship.py) ──
FONT_AXIS_LABEL = 20
FONT_TICK       = 16
FONT_TITLE      = 20
FONT_LEGEND     = 14
FONT_STARS      = 26

# Colors for the focused AF2 models, sampled from the provided legend
AF2_COLORS = {
    "WT":     "#E8DFC8",
    "E1135K": "#9ACD32",
    "G402S":  "#228B22",
    "I1186T": "#6E3678",
    "Q1060M": "#007A82",
    # Not in the provided legend — chosen to stay distinct from the above
    "G406R":  "#FB8C00",
    "T1056Y": "#D81B60",
}
# Experimental-structure styling per plot
EXP_STYLE = {
    "focused": {"marker": "o", "size": 70,  "colors": {"8FD7": "#808080", "8HMB": "#BFBFBF"}},
    "allAF2":  {"marker": "D", "size": 100, "colors": {"8FD7": "#808080", "8HMB": "#BFBFBF"}},
}
FALLBACK_COLORS = ["#8D6E63", "#546E7A", "#FFB300", "#039BE5"]
# ============================================================

OUT_DIR = f"results/{RECEPTOR}"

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

# ── Load and prepare data (shared by both plots) ─────────────
def load_base_df():
    print(f"Loading logs for {RECEPTOR} ({LIGAND_TYPE})...")
    raw = load_logs(RECEPTOR, LIGAND_TYPE)
    print(f"Loaded {len(raw)} mode records")

    raw["affinity"] = pd.to_numeric(raw["affinity"], errors="coerce")
    raw = raw.dropna(subset=["affinity"])

    parsed = raw["pdb_name"].apply(parse_pdb_name)
    raw["mutation"]   = parsed.apply(lambda x: x[0])
    raw["responsive"] = parsed.apply(lambda x: x[1])
    raw["replicate"]  = parsed.apply(lambda x: x[2])

    # Requested crystal structures + Responsive (R) models of the chosen rank only
    df_ = raw[
        ((raw["responsive"] == "crystal") & raw["mutation"].isin(CRYSTAL_STRUCTURES))
        | ((raw["responsive"] == "R") & (raw["replicate"] == AF2_RANK))
    ].copy()

    if df_[df_["responsive"] == "crystal"].empty:
        print(f"ERROR: None of the requested crystal structures found: {CRYSTAL_STRUCTURES}")
        sys.exit(1)
    if df_[df_["responsive"] == "R"].empty:
        print(f"ERROR: No AF2 data found for rank {AF2_RANK}")
        sys.exit(1)
    return df_

def ordered_af2(names):
    """FIRST_AF2 first (if present), then the rest alphabetically."""
    names = set(names)
    first = [FIRST_AF2] if FIRST_AF2 in names else []
    return first + sorted(names - set(first))

def p_fmt(p):
    return "p<0.0001" if p < 0.0001 else f"p={p:.3g}"

# ── Statistics: ANOVA + Tukey HSD + compact letter display ───
def run_stats(df, groups):
    values = {m: df[df["mutation"] == m]["affinity"].values for m in groups}
    stat_groups = [m for m in groups if len(values[m]) >= 2]

    f_stat, f_p = f_oneway(*[values[m] for m in stat_groups])
    stat_df = df[df["mutation"].isin(stat_groups)]
    tukey = pairwise_tukeyhsd(endog=stat_df["affinity"].values,
                               groups=stat_df["mutation"].values, alpha=ALPHA)
    tdf = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])

    nonsig, padj = {}, {}
    for _, r in tdf.iterrows():
        key = frozenset((r["group1"], r["group2"]))
        nonsig[key] = not bool(r["reject"])
        padj[key]   = r["p-adj"]

    # Greedy compact letter display: each set is a clique of groups that are
    # pairwise NOT significantly different. Processed lowest mean (best score) first.
    means = {m: np.mean(values[m]) for m in stat_groups}
    sets = []
    for g in sorted(stat_groups, key=lambda m: means[m]):
        joined = False
        for s in sets:
            if all(nonsig.get(frozenset((g, m)), True) for m in s):
                s.add(g)
                joined = True
        if not joined:
            sets.append({g})

    return {
        "stat_groups": stat_groups, "values": values, "means": means,
        "F": f_stat, "F_p": f_p, "df_between": len(stat_groups) - 1,
        "df_within": len(stat_df) - len(stat_groups),
        "tukey_df": tdf, "nonsig": nonsig, "padj": padj, "sets": sets,
    }

# ── Plot builder ─────────────────────────────────────────────
def build_plot(base_df, af2_groups, tag, title_note):
    style = EXP_STYLE[tag]
    df = base_df[(base_df["responsive"] == "crystal") | base_df["mutation"].isin(af2_groups)]
    crystal_muts = [s for s in CRYSTAL_STRUCTURES if s in df["mutation"].unique()]
    af2_muts     = ordered_af2(df[df["responsive"] == "R"]["mutation"].unique())
    mutations    = crystal_muts + af2_muts

    missing = [m for m in af2_groups if m not in af2_muts]
    if missing:
        print(f"WARNING [{tag}]: AF2 models not found in logs: {missing}")

    colors, fb = {}, iter(FALLBACK_COLORS)
    for m in mutations:
        colors[m] = style["colors"].get(m) or AF2_COLORS.get(m) or next(fb)
    pos = {m: i for i, m in enumerate(mutations)}

    print(f"\n===== {tag}: {mutations} =====")
    st = run_stats(df, mutations)
    print(f"One-way ANOVA: F({st['df_between']}, {st['df_within']}) = {st['F']:.3f}, p = {st['F_p']:.4g}")

    tdf = st["tukey_df"].copy()
    tdf["stars"] = tdf["p-adj"].apply(
        lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns")
    csv_path = f"{OUT_DIR}/violin_{LIGAND_TYPE}_SI_{tag}_{AF2_RANK}_tukey_stats.csv"
    os.makedirs(OUT_DIR, exist_ok=True)
    tdf.to_csv(csv_path, index=False)
    print(tdf.to_string(index=False))

    # Asterisk count per group: set index + 1 (1 = best-scoring cluster).
    # A group that belongs to several sets (non-transitive Tukey result)
    # shows each of its counts, e.g. "*/**".
    counts = {m: [] for m in st["stat_groups"]}
    for i, s in enumerate(st["sets"], start=1):
        for g in s:
            counts[g].append(i)
    star_label = {m: "/".join("*" * c for c in sorted(cs)) for m, cs in counts.items()}
    overlap = [m for m, cs in counts.items() if len(cs) > 1]
    if overlap:
        print(f"NOTE [{tag}]: groups in more than one cluster: {overlap}")
    print("Asterisk groups:")
    for i, s in enumerate(st["sets"], start=1):
        print(f"  {'*' * i}: {sorted(s, key=lambda m: pos[m])}")

    # ── Draw ────────────────────────────────────────────────
    rng = np.random.default_rng(JITTER_SEED)
    fig, ax = plt.subplots(figsize=(max(14, len(mutations) * 1.6), 11))
    VIOLIN_WIDTH = 0.6

    for mut in mutations:
        sub, x, color = df[df["mutation"] == mut]["affinity"].values, pos[mut], colors[mut]
        if len(sub) < 2:
            continue
        pad = max((sub.max() - sub.min()) * 0.3, 0.2)
        y_range = np.linspace(sub.min() - pad, sub.max() + pad, 400)
        kde = gaussian_kde(sub, bw_method=KDE_BW)
        kde_vals = kde(y_range)
        kde_vals = kde_vals / kde_vals.max() * (VIOLIN_WIDTH / 2)

        ax.fill_betweenx(y_range, x - kde_vals, x + kde_vals,
                         alpha=0.2, color=color, linewidth=0)
        ax.plot(x - kde_vals, y_range, color=color, linewidth=1.0, alpha=0.5)
        ax.plot(x + kde_vals, y_range, color=color, linewidth=1.0, alpha=0.5)

        median = np.median(sub)
        half_w = min(kde(np.array([median]))[0] / kde_vals.max() * (VIOLIN_WIDTH / 2) * 0.4, 0.4)
        ax.hlines(median, x - half_w, x + half_w,
                  color=color, linewidth=1.2, alpha=0.5, zorder=3)

    for _, row in df.iterrows():
        mut = row["mutation"]
        jitter = rng.uniform(-0.12, 0.12)
        if row["responsive"] == "crystal":
            if style["marker"] == "o":   # circle: outlined like the AF2 models
                ax.scatter(pos[mut] + jitter, row["affinity"], color=colors[mut],
                           marker="o", s=style["size"], alpha=1.0, edgecolors="black",
                           linewidths=0.8, zorder=6)
            else:
                ax.scatter(pos[mut] + jitter, row["affinity"], color=colors[mut],
                           marker=style["marker"], s=style["size"], alpha=1.0,
                           edgecolors="none", zorder=6)
        else:
            ax.scatter(pos[mut] + jitter, row["affinity"], color=colors[mut],
                       marker="o", s=60, alpha=0.85, edgecolors="black",
                       linewidths=0.8, zorder=5)

    # Separator between experimental structures and AF2 models
    if crystal_muts and af2_muts:
        ax.axvline(len(crystal_muts) - 0.5, color="#aaaaaa", linewidth=1.0,
                   linestyle="--", alpha=0.6)

    # Asterisks above each violin — same count = same statistical group
    y_hi = df["affinity"].max()
    y_lo = df["affinity"].min()
    span = y_hi - y_lo
    top = y_hi
    for m in st["stat_groups"]:
        sub = st["values"][m]
        violin_top = sub.max() + max((sub.max() - sub.min()) * 0.3, 0.2)  # matches KDE pad
        gy = violin_top + span * 0.04
        ax.text(pos[m], gy, star_label[m], ha="center", va="center",
                fontsize=FONT_STARS, fontweight="bold", color="#222222", zorder=8)
        top = max(top, gy)
    ax.set_ylim(y_lo - span * 0.15, top + span * 0.08)
    if AFFINITY_YLIM != (None, None):
        ax.set_ylim(*AFFINITY_YLIM)

    # Axes
    ax.set_xticks(range(len(mutations)))
    ax.set_xticklabels(mutations, rotation=35, ha="right", fontsize=FONT_TICK)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    ax.set_ylabel("Docking Score (kcal/mol)", fontsize=FONT_AXIS_LABEL)
    ligand_label = LIGAND_TYPE.capitalize() if LIGAND_TYPE != "both" else "Neutral + Cation"
    ax.set_title(f"AutoDock Vina — {RECEPTOR.capitalize()} ({ligand_label})  ·  Rank: {AF2_RANK}"
                 f"{title_note}", fontsize=FONT_TITLE, pad=16)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Legend 1 (right): marker key only
    handles = [
        Line2D([0], [0], marker=style["marker"], color="w",
               markerfacecolor="#808080" if style["marker"] == "o" else "#888888",
               markeredgecolor="black" if style["marker"] == "o" else "none",
               markeredgewidth=0.8, markersize=11, label="Experimental structure"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555",
               markeredgecolor="black", markeredgewidth=0.8, markersize=11,
               label=f"AF2 Rank {AF2_RANK[1:]} Model"),
    ]
    leg_markers = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1),
                            borderaxespad=0, fontsize=FONT_LEGEND, frameon=True,
                            handletextpad=0.5)
    ax.add_artist(leg_markers)

    # Legend 2 (bottom center, completely separate): asterisk groups + p-values
    entries = []
    for i, s in enumerate(st["sets"], start=1):
        members = sorted(s, key=lambda m: pos[m])
        if len(members) >= 2:
            p_in = min(st["padj"][frozenset(pr)] for pr in combinations(members, 2))
            note = f"within-group min {p_fmt(p_in)}"
        else:
            g = members[0]
            by_dist = sorted((o for o in st["stat_groups"] if o != g),
                             key=lambda o: abs(st["means"][o] - st["means"][g]))
            blocker = next((o for o in by_dist
                            if not st["nonsig"].get(frozenset((g, o)), True)), by_dist[0])
            note = f"{p_fmt(st['padj'][frozenset((g, blocker))])} vs {blocker}"
        entries.append(Line2D([], [], linestyle="none",
                              label=f"{'*' * i:<5} {', '.join(members)}   ({note})"))

    ncol = 1 if len(entries) <= 3 else 2
    ns = sorted({len(v) for v in st["values"].values()})
    n_label = str(ns[0]) if len(ns) == 1 else f"{ns[0]}-{ns[-1]}"
    title = (f"One-way ANOVA: F({st['df_between']}, {st['df_within']}) = {st['F']:.2f}, "
             f"p = {st['F_p']:.3g}   |   Tukey HSD post-hoc (α = {ALPHA})\n"
             "Same number of asterisks = statistically similar (not significantly different);\n"
             "different numbers of asterisks = significantly different\n"
             f"Pose-level comparison: n = {n_label} docking modes per group (single Vina run)")
    leg_stats = ax.legend(handles=entries, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                          ncol=ncol, title=title, fontsize=FONT_LEGEND,
                          title_fontsize=FONT_LEGEND, frameon=True, handlelength=0,
                          handletextpad=0, columnspacing=2.5, prop={"family": "monospace",
                                                                    "size": FONT_LEGEND - 1})
    leg_stats.get_title().set_multialignment("center")

    plt.tight_layout()
    out_png = f"{OUT_DIR}/violin_{LIGAND_TYPE}_SI_{tag}_{AF2_RANK}.png"
    plt.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {out_png}\nTukey table saved to {csv_path}")

for LIGAND_TYPE in LIGAND_TYPES:
    base_df = load_base_df()
    build_plot(base_df, FOCUSED_AF2, "focused", "")
    build_plot(base_df, sorted(base_df[base_df["responsive"] == "R"]["mutation"].unique()), "allAF2", "")
