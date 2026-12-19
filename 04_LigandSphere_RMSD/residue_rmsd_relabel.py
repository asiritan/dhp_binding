#!/usr/bin/env python3
"""
residue_rmsd_relabel.py

Re-plots the per-residue RMSD line plots (backbone + all-atom) from an
existing residue_lists_two_sphere.csv, WITHOUT re-running any structural
alignment. Added alongside rmsd_two_sphere2.py's own residue-RMSD plots
(section 3/3b of generate_plots()) -- not a replacement for them:

  - One-letter amino acid codes on the x-axis (e.g. "V1042") instead of
    "1042_VAL".
  - Approximate S5 / S6 / Domain III / Domain IV annotation bars drawn
    below the full-range plot, inferred from the two large gaps in the
    plotted (pocket+allosteric) residue set: 1063->1125 and 1185->1461.
    These boundaries are NOT literature/UniProt transmembrane-segment
    boundaries -- they only mark where the plotted residue selection
    happens to jump, which is why every annotated row is labeled
    "(approx.)" and the figure carries a footnote saying so.
  - Separate zoomed-in panels for residues 1125-1130, 1170-1185 and
    1502-1507 (one figure per model, three side-by-side subplots).

Outputs go to <dir>/plots_relabeled/, a new directory, so the original
<dir>/plots/ outputs from rmsd_two_sphere2.py are untouched.

Usage (run from within a Relaxed/ or Nonrelaxed/ directory that already
has residue_lists_two_sphere.csv, i.e. after rmsd_two_sphere2.py has
already been run there):

    python3 residue_rmsd_relabel.py --dir .
"""

from pathlib import Path
import argparse
import datetime
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Standard 3-letter -> 1-letter amino acid code map.
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Approximate segment/domain boundaries, inferred from the two large gaps
# in the plotted (pocket + allosteric) residue set (1063->1125 and
# 1185->1461). NOT structural/literature S5-S6 boundaries -- see module
# docstring.
SEGMENT_BOUNDS = [("S5", 1042, 1063), ("S6", 1125, 1185), ("S5/S6", 1461, 1517)]
DOMAIN_BOUNDS = [("Domain III", 1042, 1185), ("Domain IV", 1461, 1517)]

ZOOM_WINDOWS = [(1125, 1130), (1170, 1185), (1502, 1507)]


def _display_model_label(model_name):
    import re
    return re.sub(r"(_R\d+).*$", r"\1", model_name)


def _one_letter_label(resnum, resname):
    code = AA3TO1.get(resname.upper(), "X")
    return f"{code}{int(resnum)}"


def _ligand_log_path(cwd="."):
    d = Path(cwd).resolve()
    if d.name in ("Relaxed", "Nonrelaxed", "Combined"):
        ligand_dir = d.parent
    else:
        ligand_dir = d
    return ligand_dir / f"{ligand_dir.name}.log"


def _append_log(cwd, script, command, inputs, outputs, notes=None):
    path = _ligand_log_path(cwd)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as fh:
        fh.write(f"\n{'-'*70}\n[{ts}] {script}\n")
        fh.write(f"Directory : {Path(cwd).resolve()}\n")
        fh.write(f"Command   : {command}\n")
        if notes:
            fh.write(f"Notes     : {notes}\n")
        fh.write(f"Inputs ({len(inputs)}):\n")
        for i in inputs:
            fh.write(f"  - {i}\n")
        fh.write(f"Outputs ({len(outputs)}):\n")
        for o in outputs:
            fh.write(f"  - {o}\n")
        fh.write(f"{'-'*70}\n")


def _padded_range(values, pad_frac=0.05):
    values = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not values:
        return None
    lo, hi = min(values), max(values)
    pad = (hi - lo) * pad_frac or 0.1
    return (lo - pad, hi + pad)


# Reference model whose RMSD range sets the shared y-axis scale for every
# model's plot (both the full-range and the zoom panels), so magnitudes are
# directly comparable across models. I1186T mutates a residue inside the
# 1170-1185 zoom window and has the largest RMSD swing of any model here, so
# using it as the scale reference also means no other model's points get
# clipped.
REFERENCE_MODEL_SUBSTR = "I1186T"


def _find_reference_model(models):
    candidates = [m for m in models if REFERENCE_MODEL_SUBSTR.upper() in m.upper()]
    return candidates[0] if candidates else None


def _reference_ylim(df_res, res_col, ref_model, pad_frac=0.05):
    """Padded (lo, hi) anchored to the reference model's values, but widened
    (never narrowed) to cover every other model's values too, so the shared
    scale never silently clips another model's points off the plot."""
    all_vals = df_res[res_col].tolist()
    ref_vals = df_res[df_res["Model"] == ref_model][res_col].tolist() if ref_model is not None else []
    vals = ref_vals if ref_vals else all_vals
    lo = min(vals + all_vals) if all_vals else None
    hi = max(vals + all_vals) if all_vals else None
    if lo is None:
        return None
    pad = (hi - lo) * pad_frac or 0.1
    return (lo - pad, hi + pad)


def _reference_window_ylims(df_res, res_col, ref_model, pad_frac=0.1):
    """Dict {(start, end): (lo, hi)} of padded y-limits for each zoom
    window, anchored to the reference model's values in that window but
    widened (never narrowed) to cover every other model's values in that
    same window, so no model's points get clipped off the shared scale."""
    out = {}
    for start, end in ZOOM_WINDOWS:
        win_all = df_res[(df_res["Residue_Number_sort"] >= start) &
                          (df_res["Residue_Number_sort"] <= end)]
        all_vals = win_all[res_col].tolist()
        if ref_model is not None:
            ref_vals = win_all[win_all["Model"] == ref_model][res_col].tolist()
        else:
            ref_vals = []
        vals = (ref_vals if ref_vals else all_vals) + all_vals
        out[(start, end)] = _padded_range(vals, pad_frac=pad_frac)
    return out


def _draw_annotation_row(ax, x_order_nums, bounds, color):
    """Draw one row of bracket+diamond segment/domain annotations under a
    full-range residue plot. x_order_nums is the ordered list of residue
    numbers actually on the x-axis (so brackets land on real tick
    positions, not interpolated ones)."""
    ax.set_xlim(-0.5, len(x_order_nums) - 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for label, start, end in bounds:
        # Snap to the nearest plotted residue numbers actually within [start, end].
        idxs = [i for i, n in enumerate(x_order_nums) if start <= n <= end]
        if not idxs:
            continue
        x0, x1 = min(idxs), max(idxs)
        y = 0.5
        ax.plot([x0, x1], [y, y], color=color, linewidth=1.5, zorder=1)
        ax.plot([x0, x1], [y, y], color=color, marker="D", markersize=5,
                 linestyle="none", zorder=2)
        ax.text((x0 + x1) / 2, y + 0.3, f"{label} (approx.)",
                 ha="center", va="bottom", fontsize=9, color=color)


def plot_full_range(df_res, model, res_col, ylabel, title_suffix, x_order_nums,
                     res_x_order_labels, ylim, out_path):
    sub = df_res[df_res["Model"] == model].copy()
    if sub.empty:
        return
    sub["res_label"] = pd.Categorical(sub["res_label"], categories=res_x_order_labels, ordered=True)
    sub = sub.sort_values("res_label")

    labels = sub["res_label"].tolist()
    xs = np.arange(len(labels))
    num_labels = len(labels)

    fig = plt.figure(figsize=(max(12, num_labels * 0.2), 6.2))
    gs = gridspec.GridSpec(3, 1, height_ratios=[5, 0.6, 0.6], hspace=0.15, figure=fig)
    ax = fig.add_subplot(gs[0])
    ax_seg = fig.add_subplot(gs[1], sharex=ax)
    ax_dom = fig.add_subplot(gs[2], sharex=ax)

    ax.plot(xs, sub[res_col], marker="o", linestyle="none", markersize=5)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Residue RMSD{title_suffix} — {_display_model_label(model)}")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, num_labels - 0.5)
    ax.tick_params(axis="x", labelbottom=False)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels(labels, rotation=90, fontsize=8)

    _draw_annotation_row(ax_seg, x_order_nums, SEGMENT_BOUNDS, "#1f5c7a")
    _draw_annotation_row(ax_dom, x_order_nums, DOMAIN_BOUNDS, "#1f5c7a")

    fig.text(0.01, 0.005,
              "Segment/domain boundaries are approximate: inferred from gaps in the "
              "plotted pocket+allosteric residue selection, not literature TM boundaries.",
              fontsize=7, color="gray", ha="left", va="bottom")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_zoom(df_res, model, res_col, ylabel, title_suffix, out_path, window_ylims=None):
    sub_model = df_res[df_res["Model"] == model].copy()
    if sub_model.empty:
        return

    fig, axes = plt.subplots(1, len(ZOOM_WINDOWS), figsize=(14, 4), sharey=False)
    any_data = False
    for ax, window in zip(axes, ZOOM_WINDOWS):
        start, end = window
        win = sub_model[(sub_model["Residue_Number_sort"] >= start) &
                         (sub_model["Residue_Number_sort"] <= end)].copy()
        win = win.sort_values("Residue_Number_sort")
        if win.empty:
            ax.set_visible(False)
            continue
        any_data = True
        labels = win["res_label"].tolist()
        xs = np.arange(len(labels))
        ax.plot(xs, win[res_col], marker="o", linestyle="none", markersize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=90, fontsize=9)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_title(f"{start}–{end}", fontsize=10)
        ax.set_ylabel(ylabel)
        if window_ylims and window in window_ylims and window_ylims[window]:
            ax.set_ylim(*window_ylims[window])

    if not any_data:
        plt.close(fig)
        return

    fig.suptitle(f"Residue RMSD{title_suffix} (zoom) — {_display_model_label(model)}", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate(out_dir="."):
    out_dir = Path(out_dir)
    residue_csv = out_dir / "residue_lists_two_sphere.csv"
    if not residue_csv.exists():
        raise FileNotFoundError(
            f"{residue_csv} not found -- run rmsd_two_sphere2.py in this directory first."
        )

    plots_dir = out_dir / "plots_relabeled"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_res = pd.read_csv(residue_csv)
    df_res["Residue_Number_sort"] = pd.to_numeric(df_res["Residue_Number"], errors="coerce")
    df_res["res_label"] = df_res.apply(
        lambda r: _one_letter_label(r["Residue_Number"], r["Residue_Name"]), axis=1
    )

    df_res_sorted = df_res.sort_values("Residue_Number_sort")
    res_x_order_labels = df_res_sorted["res_label"].drop_duplicates().tolist()
    x_order_nums = df_res_sorted["Residue_Number_sort"].drop_duplicates().astype(int).tolist()

    res_col = "Residue_RMSD"
    res_col_aa = "Residue_RMSD_AllAtom"

    models = df_res["Model"].unique()
    ref_model = _find_reference_model(models)
    if ref_model is None:
        print(f"WARNING: no model matching '{REFERENCE_MODEL_SUBSTR}' found in {residue_csv} -- "
              "falling back to the all-model range for the shared y-scale.")
    else:
        print(f"Using {ref_model!r} as the shared y-axis scale reference.")

    res_ylim = _reference_ylim(df_res, res_col, ref_model)
    res_ylim_aa = _reference_ylim(df_res, res_col_aa, ref_model) if res_col_aa in df_res.columns else None

    zoom_ylims = _reference_window_ylims(df_res, res_col, ref_model)
    zoom_ylims_aa = (_reference_window_ylims(df_res, res_col_aa, ref_model)
                      if res_col_aa in df_res.columns else None)

    written = []

    for model in models:
        bb_path = plots_dir / f"residue_rmsd_line_{model}.png".replace(os.sep, "_")
        plot_full_range(df_res, model, res_col, "Residue Backbone RMSD (Å)", "",
                         x_order_nums, res_x_order_labels, res_ylim, bb_path)
        written.append(bb_path)

        zoom_bb_path = plots_dir / f"residue_rmsd_zoom_{model}.png".replace(os.sep, "_")
        plot_zoom(df_res, model, res_col, "Residue Backbone\nRMSD (Å)", "", zoom_bb_path,
                  window_ylims=zoom_ylims)
        written.append(zoom_bb_path)

        if res_col_aa in df_res.columns:
            aa_path = plots_dir / f"residue_rmsd_allatom_line_{model}.png".replace(os.sep, "_")
            plot_full_range(df_res, model, res_col_aa, "Residue All-Atom RMSD (Å)", " (All-Atom)",
                             x_order_nums, res_x_order_labels, res_ylim_aa, aa_path)
            written.append(aa_path)

            zoom_aa_path = plots_dir / f"residue_rmsd_allatom_zoom_{model}.png".replace(os.sep, "_")
            plot_zoom(df_res, model, res_col_aa, "Residue All-Atom\nRMSD (Å)", " (All-Atom)", zoom_aa_path,
                      window_ylims=zoom_ylims_aa)
            written.append(zoom_aa_path)

    print(f"Wrote {len(written)} plot(s) to: {plots_dir.resolve()}")
    return residue_csv, written, plots_dir


def main():
    parser = argparse.ArgumentParser(
        description="Re-plot residue RMSD (one-letter codes, zoom panels, approx. domain labels) "
                     "from an existing residue_lists_two_sphere.csv, into a new plots_relabeled/ dir."
    )
    parser.add_argument("--dir", type=str, default=".", help="Directory with residue_lists_two_sphere.csv")
    args = parser.parse_args()

    residue_csv, written, plots_dir = generate(out_dir=args.dir)

    import sys
    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=args.dir,
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[str(residue_csv)],
        outputs=[str(p) for p in written],
        notes="Re-plot only (no re-alignment): one-letter residue codes, zoom panels "
              "(1125-1130, 1170-1185, 1502-1507), approximate S5/S6/Domain III/IV "
              "annotation bars inferred from gaps in the plotted residue selection, "
              f"y-axis scale shared across all models, anchored to {REFERENCE_MODEL_SUBSTR} and "
              "widened (never narrowed) to cover every other model so nothing is clipped. "
              f"Output dir: {plots_dir.resolve()}",
    )


if __name__ == "__main__":
    main()
