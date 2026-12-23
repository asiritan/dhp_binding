import re
import os
import math
import colorsys
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch


def fmt_sig(v, sig=3, signed=False):
    """Exactly `sig` significant figures, trailing zeros kept (unlike '%.3g',
    which would print E1135K's +0.080 difference as '+0.08')."""
    d = 0 if v == 0 else max(sig - int(math.floor(math.log10(abs(v)))) - 1, 0)
    s = f"{v:.{d}f}"
    if signed and v > 0:
        s = "+" + s
    return s

# ============================================================
#   EDIT THESE BEFORE EACH RUN
#   Special-issue "best docking score" bar charts, Rank 1 only:
#     1. cation   2. neutral   3. difference (cation - neutral)
#   Same structures, order and colors as plot_violin_SI.py (focused set).
#   Best score = Vina mode 1 (the most negative affinity) per structure.
# ============================================================
RECEPTOR = "benidipine"

CRYSTAL_STRUCTURES = ["8FD7", "8HMB"]                         # shown first
AF2_STRUCTURES     = ["WT", "E1135K", "G402S", "I1186T", "Q1060M"]
AF2_RANK           = "R1"
DPI                = 300

# ── Font sizes (same as the violin figures) ──
FONT_AXIS_LABEL = 24
FONT_TICK       = 20
FONT_TITLE      = 24
FONT_LEGEND     = 16
FONT_VALUE      = 17
FONT_SIDE       = 18

# Colors copied from plot_violin_SI.py (focused-plot scheme)
COLORS = {
    "8FD7":   "#808080",
    "8HMB":   "#BFBFBF",
    "WT":     "#E8DFC8",
    "E1135K": "#9ACD32",
    "G402S":  "#228B22",
    "I1186T": "#6E3678",
    "Q1060M": "#007A82",
}
# Softer shades for the bar charts: keep each violin hue, reduce saturation, mix in white
MUTE_SATURATION = 0.55    # fraction of original saturation kept (1.0 = unchanged)
MUTE_WHITE      = 0.22    # fraction of white mixed in afterwards
# ============================================================

def muted(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) / 255 for i in (0, 2, 4)]
    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(hh, ss * MUTE_SATURATION, vv)
    r, g, b = [c + (1 - c) * MUTE_WHITE for c in (r, g, b)]
    return "#{:02x}{:02x}{:02x}".format(round(r * 255), round(g * 255), round(b * 255))

BAR_COLORS = {k: muted(v) for k, v in COLORS.items()}

OUT_DIR = f"results/{RECEPTOR}"

# ── Parse vina log ───────────────────────────────────────────
def parse_vina_log(log_path):
    records, pdb_name, in_table = [], "", False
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
                m = re.match(r"^\s+(\d+)\s+(-?[0-9]+\.?[0-9]*)\s+(-?[0-9]+\.?[0-9]*)\s+(-?[0-9]+\.?[0-9]*)", line)
                if m:
                    records.append({"pdb_name": pdb_name, "mode": int(m.group(1)),
                                    "affinity": float(m.group(2))})
                elif line.strip() == "" or "Done:" in line:
                    in_table = False
    return pd.DataFrame(records)

def load_logs(receptor, ligand_type):
    log_dir = f"results/{receptor}/{ligand_type}/logs"
    logs = sorted(glob.glob(f"{log_dir}/vina_*.log"))
    if not logs:
        print(f"ERROR: no vina logs in {log_dir}")
        sys.exit(1)
    frames = [parse_vina_log(l) for l in logs]
    return pd.concat([f for f in frames if not f.empty], ignore_index=True)

def parse_pdb_name(name):
    m = re.match(r"^(.+?)_(NR|R)_(R\d+)", name)
    if m:
        return m.group(1), m.group(2), m.group(3)
    code = re.match(r"^([A-Za-z0-9]{4})", name)
    return (code.group(1).upper() if code else name), "crystal", ""

ORDER = CRYSTAL_STRUCTURES + AF2_STRUCTURES

def best_scores(ligand_type):
    raw = load_logs(RECEPTOR, ligand_type)
    p = raw["pdb_name"].apply(parse_pdb_name)
    raw["name"], raw["kind"], raw["rep"] = p.apply(lambda x: x[0]), p.apply(lambda x: x[1]), p.apply(lambda x: x[2])
    keep = raw[(raw["name"].isin(ORDER)) &
               ((raw["kind"] == "crystal") | ((raw["kind"] == "R") & (raw["rep"] == AF2_RANK)))]
    best = keep.groupby("name")["affinity"].min()          # most negative = best (== mode 1)
    missing = [s for s in ORDER if s not in best.index]
    if missing:
        print(f"WARNING [{ligand_type}]: no data for {missing}")
    return best.reindex(ORDER)

# ── Plot builder ─────────────────────────────────────────────
def bar_plot(values, title, xlabel, out_png, difference=False):
    names = [s for s in ORDER if pd.notna(values[s])]
    vals  = [values[s] for s in names]
    fig, ax = plt.subplots(figsize=(14, 8.5))
    ypos = list(range(len(names)))
    ax.barh(ypos, vals, color=[BAR_COLORS[s] for s in names], edgecolor="black",
            linewidth=0.8, height=0.7, zorder=3)

    span = max(abs(v) for v in vals)
    pad  = span * 0.015 if difference else 0.03    # score plots use a cut-off axis (~0.5 kcal/mol per tick)
    for y, v in zip(ypos, vals):
        if difference:
            ha = "left" if v >= 0 else "right"
            ax.text(v + (pad if v >= 0 else -pad), y, fmt_sig(v, signed=True), va="center", ha=ha,
                    fontsize=FONT_VALUE, fontweight="bold", color="#222222")
        else:
            ax.text(v - pad, y, fmt_sig(v), va="center", ha="right",
                    fontsize=FONT_VALUE, fontweight="bold", color="#222222")

    n_exp = sum(s in CRYSTAL_STRUCTURES for s in names)
    if 0 < n_exp < len(names):
        ax.axhline(n_exp - 0.5, color="#aaaaaa", linewidth=1.0, linestyle="--", alpha=0.8, zorder=1)

    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=FONT_TICK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="x", labelsize=FONT_TICK)
    ax.set_xlabel(xlabel, fontsize=FONT_AXIS_LABEL)
    ax.set_title(title, fontsize=FONT_TITLE, pad=46 if difference else 16)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    if difference:
        ax.axvline(0, color="black", linewidth=1.2, zorder=4)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6, zorder=0)

    if difference:
        lim = span * 1.25
        ax.set_xlim(-lim, lim)
        ax.text(-lim, -0.78, "◀  Favors Cation", ha="left", va="bottom", fontsize=FONT_SIDE,
                style="italic", color="#555555")
        ax.text(lim, -0.78, "Favors Neutral  ▶", ha="right", va="bottom", fontsize=FONT_SIDE,
                style="italic", color="#555555")
    else:
        # Axis is cut off near the weakest score (as in the original plot) so
        # differences between structures are visible; bars are anchored at the right edge.
        ax.set_xlim(min(vals) - 0.6, max(vals) + 0.4)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))

    ax.legend(handles=[
        Patch(facecolor=BAR_COLORS["8FD7"], edgecolor="black", label="Experimental structure"),
        Patch(facecolor="#AAAAAA", edgecolor="black", label=f"AF2 Rank {AF2_RANK[1:]} Model"),
    ], loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
       fontsize=FONT_LEGEND, frameon=True)

    plt.tight_layout()
    plt.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")

os.makedirs(OUT_DIR, exist_ok=True)
cation  = best_scores("cation")
neutral = best_scores("neutral")
diff    = cation - neutral                    # negative = cation binds more strongly

table = pd.DataFrame({"neutral_best": neutral, "cation_best": cation, "difference_cation_minus_neutral": diff})
csv_path = f"{OUT_DIR}/best_scores_SI_{AF2_RANK}.csv"
table.round(3).to_csv(csv_path, index_label="structure")
print(table.round(3).to_string())

for lt, vals in [("cation", cation), ("neutral", neutral)]:
    bar_plot(vals, f"AutoDock Vina — {RECEPTOR.capitalize()} ({lt.capitalize()})  ·  Rank: {AF2_RANK}\nBest Docking Score",
             "Best Docking Score (kcal/mol)", f"{OUT_DIR}/best_scores_SI_{lt}_{AF2_RANK}.png")

bar_plot(diff, f"AutoDock Vina — {RECEPTOR.capitalize()}  ·  Rank: {AF2_RANK}\nCation vs Neutral Binding Preference",
         "Δ Score  (cation − neutral)  kcal/mol", f"{OUT_DIR}/best_scores_SI_difference_{AF2_RANK}.png",
         difference=True)
print(f"Table saved to {csv_path}")
