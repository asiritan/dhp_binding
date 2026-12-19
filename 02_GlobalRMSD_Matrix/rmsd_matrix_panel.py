#!/usr/bin/env python3
"""
rmsd_matrix_panel.py

Two-panel RMSD heatmap (Backbone | Sidechain) with ONE shared colorbar and
one shared color scale, built from the labeled matrix CSVs already written by
rmsd_matrix_backbone.py / rmsd_matrix_sidechain.py (global level) or
residue_list_rmsd_matrix.py (pocket level). The figure carries no
"global"/"pocket" wording -- that is stated in the caption.

The scale runs from 0 to the largest value found in this run's BB and SC
CSVs plus any extra --scale_csv files (e.g. the sibling Relaxed/Nonrelaxed/
Combined matrices), so related panels are directly comparable.

If the matrix mixes Nonrelaxed and Relaxed models ('rel_' prefix, Nonrelaxed
block first), black lines split it into quadrants and bold group labels are
added; tick labels drop 'rel_' and a trailing '_R1'.
"""

import os
import re
import sys
import csv
import argparse
import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _sizes(n):
    """Font sizes (pt). Panel titles stay slightly larger than the group
    labels; everything scales up for big matrices, whose figures are bigger."""
    if n <= 12:
        return dict(tick=12, group=15, title=17, cbar=14)
    return dict(tick=12, group=22, title=25, cbar=18)


def _ligand_log_path(cwd="."):
    d = Path(cwd).resolve()
    ligand_dir = d.parent if d.name in ("Relaxed", "Nonrelaxed", "Combined") else d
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


def read_matrix_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    labels = rows[0][1:]
    mat = np.array([[float(c) for c in r[1:]] for r in rows[1:]])
    return labels, mat


def _display_labels(names):
    """'rel_E1135K_R1_S23.pdb' -> 'E1135K'; other ranks keep their suffix
    ('E1135K_R2'). In a mixed Nonrelaxed+Relaxed matrix the quadrants show the
    group, so no 'rel_' is kept; in a single-group matrix 'rel_' is restored
    only if two labels would otherwise collide."""
    parts = []
    for n in names:
        s = re.sub(r"(_R\d+).*$", r"\1", n)
        if s == n and s.lower().endswith(".pdb"):
            s = s[:-4]
        relaxed = s.startswith("rel_")
        if relaxed:
            s = s[len("rel_"):]
        s = re.sub(r"_R1$", "", s)
        parts.append((s, relaxed))
    out = [s for s, _ in parts]
    n_rel = sum(r for _, r in parts)
    mixed = 0 < n_rel < len(parts)
    if not mixed and len(set(out)) != len(out):
        out = [("rel_" + s) if relaxed else s for s, relaxed in parts]
    return out


def _group_split(raw_labels):
    """Return n_nonrelaxed if labels are [Nonrelaxed block][Relaxed block],
    else None (single-group or interleaved matrix)."""
    rel = [os.path.basename(l).startswith("rel_") for l in raw_labels]
    n, n_rel = len(rel), sum(rel)
    n_non = n - n_rel
    if n_rel == 0 or n_non == 0 or rel != [False] * n_non + [True] * n_rel:
        return None
    return n_non


def _decorate_groups(fig, axes, n_non, n, fs):
    b = n_non - 0.5
    for ax in axes:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.axhline(b, color="black", lw=2)
        ax.axvline(b, color="black", lw=2)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    spans = (("Nonrelaxed", (-0.5, b)), ("Relaxed", (b, n - 0.5)))
    for k, ax in enumerate(axes):
        inv = ax.transAxes.inverted()
        y0 = min(inv.transform((0, t.get_window_extent(rend).y0))[1] for t in ax.get_xticklabels())
        for name, (lo, hi) in spans:
            mid = (lo + hi) / 2
            ax.text(mid, y0 - 0.03, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=fs["group"], fontweight="bold")
            if k == 0:   # row group labels only on the left-most panel
                x0 = min(inv.transform((t.get_window_extent(rend).x0, 0))[0] for t in ax.get_yticklabels())
                ax.text(x0 - 0.03, mid, name, transform=ax.get_yaxis_transform(),
                        rotation=90, ha="right", va="center",
                        fontsize=fs["group"], fontweight="bold")


def main():
    ap = argparse.ArgumentParser(description="Backbone | Sidechain RMSD heatmap panel with one shared colorbar")
    ap.add_argument("--bb_csv", required=True)
    ap.add_argument("--sc_csv", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--scale_csv", action="append", default=[], help="Extra matrix CSV(s) whose values are folded into the shared color scale (repeatable)")
    args = ap.parse_args()

    lab_bb, bb = read_matrix_csv(args.bb_csv)
    lab_sc, sc = read_matrix_csv(args.sc_csv)
    if lab_bb != lab_sc:
        sys.exit("ERROR: backbone and sidechain CSVs have different model labels/order")

    vmax = max(bb.max(), sc.max())
    for p in args.scale_csv:
        if os.path.exists(p) and os.path.getsize(p) > 0:
            vmax = max(vmax, read_matrix_csv(p)[1].max())
    vmin = 0.0

    n = len(lab_bb)
    disp = _display_labels(lab_bb)
    # Fixed-size square panels placed in inches, so the gap between panels and
    # the colorbar stays tight regardless of label length.
    p_in = 7.0 if n <= 12 else 11.0          # each heatmap's side
    fs = _sizes(n)
    L, GAP, CBGAP, CBW, R = (2.2, 0.5, 0.35, 0.25, 1.1) if n <= 12 else (3.4, 0.7, 0.45, 0.35, 1.5)
    B, T = (2.7, 1.0) if n <= 12 else (3.6, 1.3)
    W = L + 2 * p_in + GAP + CBGAP + CBW + R
    H = B + p_in + T
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([L / W, B / H, p_in / W, p_in / H]),
            fig.add_axes([(L + p_in + GAP) / W, B / H, p_in / W, p_in / H])]
    for k, (ax, mat, title) in enumerate(zip(axes, (bb, sc), ("Backbone", "Sidechain"))):
        im = ax.imshow(mat, cmap="coolwarm", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks(range(n))
        ax.set_xticklabels(disp, rotation=90, fontsize=fs["tick"])
        ax.set_yticks(range(n))
        ax.set_yticklabels(disp if k == 0 else [], fontsize=fs["tick"])
        ax.set_title(title, fontsize=fs["title"], fontweight="bold", pad=14)
    cax = fig.add_axes([(L + 2 * p_in + GAP + CBGAP) / W, B / H, CBW / W, p_in / H])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("RMSD (Å)", fontsize=fs["cbar"])
    cb.ax.tick_params(labelsize=fs["tick"])

    fig.canvas.draw()
    n_non = _group_split(lab_bb)
    if n_non is not None:
        _decorate_groups(fig, axes, n_non, n, fs)

    fig.savefig(args.out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved panel → {args.out_png}  (scale 0–{vmax:.3f} Å)")

    interpreter = os.path.basename(sys.executable) or "python3"
    _append_log(
        cwd=".",
        script=os.path.basename(sys.argv[0]),
        command=interpreter + " " + " ".join(sys.argv),
        inputs=[args.bb_csv, args.sc_csv] + list(args.scale_csv),
        outputs=[args.out_png],
        notes=f"models={n}; shared_scale=0-{vmax:.3f}; grouped_quadrants={n_non is not None}",
    )


if __name__ == "__main__":
    main()
