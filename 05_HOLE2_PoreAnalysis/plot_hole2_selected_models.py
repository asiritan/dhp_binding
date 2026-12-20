#!/usr/bin/env python3
"""
plot_hole2_selected_models.py

Pore-radius profile plot (Pore Radius vs Z-Axis), restricted to a fixed set
of models with fixed colors/legend order, zoomed to Z-Axis 170-250 (250 at
the bottom, matching the pore-profile reference figure's orientation), for
the Rank1 HOLE2 results in hole2_cav12models.xlsx. One figure with two
side-by-side panels: Nonrelaxed (left) and Relaxed (right), sharing one
legend.

Added alongside plot_hole2_tab.py -- not a replacement for it. Reads
hole2_cav12models.xlsx's "nonrelaxed" / "relaxed" tabs, and writes to a new
plots_selected/ subdirectory so nothing existing is touched.

hole2_cav12models.xlsx layout quirk: each model is 3 raw columns (xyz,
radius, blank spacer) with the model name written only in the first of the
3 columns -- not a clean 2-level header pandas can parse directly, so this
is read with openpyxl instead of pd.read_excel(header=[0,1]).
"""

from pathlib import Path
import openpyxl
import pandas as pd
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

EXCEL_FILE = "hole2_cav12models.xlsx"
TABS = {"Nonrelaxed": "nonrelaxed", "Relaxed": "relaxed"}
OUT_DIR = Path("plots_selected")
OUT_FILE = OUT_DIR / "pore_radius_relaxed_vs_nonrelaxed_zoom170-250.png"

LINE_WIDTH = 2
ZOOM_Z_TOP, ZOOM_Z_BOTTOM = 170, 250  # Z-Axis 170-250, 250 at the bottom (inverted)

# Fixed model -> color map (WT first, then mutants alphabetically for the
# legend -- the plotting order below follows this same dict order since
# Python dicts preserve insertion order). E1135K/G402S keep the same two
# green shades used in the earlier (non-zoomed) version of this plot;
# Q1060M/I1186T are updated to match the hex colors sampled from the
# reference structural-figure labels (teal and muted purple respectively).
MODEL_COLORS = {
    "WT": "black",
    "E1135K": "yellowgreen",   # distinct green shade from G402S
    "G402S": "forestgreen",
    "I1186T": "#6A506E",       # matches "I1186" label in the structural figure
    "Q1060M": "#277479",       # matches "Q1060" label in the structural figure
}


def _load_tab_models(excel_file, sheet_name, wanted_models):
    """Parse hole2_cav12models.xlsx's 3-column-per-model layout directly
    with openpyxl: row 1 has the model name in the first column of each
    3-column block (blank in the other 2), row 2 has 'xyz'/'radius'
    sub-headers, data starts row 3."""
    wb = openpyxl.load_workbook(excel_file, read_only=True, data_only=True)
    ws = wb[sheet_name]

    rows = ws.iter_rows(values_only=True)
    header1 = next(rows)
    header2 = next(rows)
    data_rows = list(rows)

    # Find each model block's starting column index (0-based) from header1.
    blocks = {}  # lowercase model name -> start col index
    for col_idx, val in enumerate(header1):
        if val is not None:
            blocks[str(val).strip().lower()] = col_idx

    out = {}
    for base_name in wanted_models:
        key = base_name.lower()
        if key not in blocks:
            print(f"WARNING: no column found for model '{base_name}' in sheet '{sheet_name}'")
            continue
        start = blocks[key]
        # Confirm the expected sub-headers right after the model name.
        assert str(header2[start]).strip().lower() == "xyz", (sheet_name, base_name, header2[start])
        assert str(header2[start + 1]).strip().lower() == "radius", (sheet_name, base_name, header2[start + 1])

        z_vals, r_vals = [], []
        for row in data_rows:
            z, r = row[start], row[start + 1]
            if z is None or r is None:
                continue
            z_vals.append(z)
            r_vals.append(r)
        out[base_name] = pd.DataFrame({"z": z_vals, "radius": r_vals})
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wanted_models = list(MODEL_COLORS.keys())  # WT, E1135K, G402S, I1186T, Q1060M

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    legend_handles = {}
    for ax, (panel_title, sheet_name) in zip(axes, TABS.items()):
        data = _load_tab_models(EXCEL_FILE, sheet_name, wanted_models)
        for model in wanted_models:  # fixed order: WT, then mutants alphabetically
            if model not in data:
                continue
            sub = data[model]
            color = MODEL_COLORS[model]
            line, = ax.plot(sub["radius"], sub["z"], label=model,
                             linewidth=LINE_WIDTH, color=color)
            legend_handles[model] = line

        ax.set_xlabel("Pore Radius (Å)")
        ax.set_title(panel_title)
        # bottom > top on purpose: 250 at the bottom, 170 at the top.
        ax.set_ylim(ZOOM_Z_BOTTOM, ZOOM_Z_TOP)

    axes[0].set_ylabel("Z-Axis")

    # One shared legend, in WT-first-then-alphabetical order.
    ordered_handles = [legend_handles[m] for m in wanted_models if m in legend_handles]
    ordered_labels = [m for m in wanted_models if m in legend_handles]
    fig.legend(ordered_handles, ordered_labels, loc="center left",
               bbox_to_anchor=(1.0, 0.5), title="Model")

    fig.suptitle(f"Pore Radius Profile — Rank1 (Nonrelaxed vs Relaxed), Z {ZOOM_Z_TOP}–{ZOOM_Z_BOTTOM}")
    fig.tight_layout(rect=[0, 0, 0.98, 1])
    fig.savefig(OUT_FILE, dpi=200, bbox_inches="tight")
    print(f"Saved: {OUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
