#!/usr/bin/env python3
"""
combined_violin.py

Pool the already-computed rmsd_summary_two_sphere.csv from a Relaxed run and
a Nonrelaxed run into one split violin plot, so Global/Pocket/Allosteric RMSD
distributions can be compared directly between the two groups. Does not
duplicate the full two-sphere analysis (no residue/atom-level plots here).
"""

import os
import re
import sys
import argparse
import datetime
from pathlib import Path


def _base_label(model_name):
    """Strip a Model filename down to a group-agnostic id, so the same
    mutant+rank shares one color/legend entry across Relaxed and Nonrelaxed,
    e.g. 'rel_E1135K_R1_S23.pdb' and 'E1135K_R1.pdb' both -> 'E1135K_R1'.
    """
    stem = model_name[:-4] if model_name.lower().endswith(".pdb") else model_name
    if stem.startswith("rel_"):
        stem = stem[len("rel_"):]
    stem = re.sub(r"_S\d+$", "", stem)
    return stem


def _ligand_log_path(cwd="."):
    """Resolve the per-ligand log file: <LigandDir>/<LigandDir>.log.
    If cwd is a Relaxed/Nonrelaxed/Combined subdirectory, log to the ligand
    root above it so all stages touching one ligand accumulate in one file.
    """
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


def main():
    ap = argparse.ArgumentParser(description="Combined Relaxed vs Nonrelaxed RMSD violin plot")
    ap.add_argument("--relaxed_dir", required=True, help="Relaxed run directory (contains rmsd_summary_two_sphere.csv)")
    ap.add_argument("--nonrelaxed_dir", required=True, help="Nonrelaxed run directory (contains rmsd_summary_two_sphere.csv)")
    ap.add_argument("--out_dir", default=".", help="Directory to write plots/ into")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import seaborn as sns

    sns.set(style="whitegrid", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 140

    relaxed_csv = Path(args.relaxed_dir) / "rmsd_summary_two_sphere.csv"
    nonrelaxed_csv = Path(args.nonrelaxed_dir) / "rmsd_summary_two_sphere.csv"

    df_relaxed = pd.read_csv(relaxed_csv)
    df_relaxed["Group"] = "Relaxed"
    df_nonrelaxed = pd.read_csv(nonrelaxed_csv)
    df_nonrelaxed["Group"] = "Nonrelaxed"

    df_rmsd = pd.concat([df_relaxed, df_nonrelaxed], ignore_index=True)

    # Exclude each group's reference/template structure (RMSD-to-self is
    # always 0 and would skew the distributions).
    df_rmsd = df_rmsd[df_rmsd["Model"] != df_rmsd["Reference"]]

    global_col = next(c for c in df_rmsd.columns if c.lower() == "global_rmsd")
    pocket_col = next(c for c in df_rmsd.columns if "pocket" in c.lower())
    allosteric_col = next(c for c in df_rmsd.columns if "allosteric" in c.lower())

    df_rmsd["BaseLabel"] = df_rmsd["Model"].apply(_base_label)

    df_long = pd.melt(
        df_rmsd,
        id_vars=["Model", "Group", "BaseLabel"],
        value_vars=[global_col, pocket_col, allosteric_col],
        var_name="RMSD_Type",
        value_name="RMSD"
    ).dropna()

    out_dir = Path(args.out_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    # Split violin (background shape): split by Group so the Relaxed/
    # Nonrelaxed distribution shapes are compared directly. The two halves
    # get distinct pastel colors -- muted/desaturated so they read as
    # background shapes and never collide with the vivid, fully-saturated
    # "husl" colors used for the per-model points below, no matter how many
    # models there are.
    half_colors = sns.color_palette("pastel", 2)
    type_order = [global_col, pocket_col, allosteric_col]
    sns.violinplot(
        data=df_long,
        x="RMSD_Type",
        y="RMSD",
        order=type_order,
        hue="Group",
        hue_order=["Relaxed", "Nonrelaxed"],
        split=True,
        inner=None,
        palette=half_colors,
        cut=0,
        bw_adjust=0.5,
        legend=False,
        ax=ax,
    )

    # Points colored by mutant+rank (matching the per-directory plots' "Model"
    # coloring/legend), dodged left/right onto the matching split-violin half.
    # Colors match the publication-wide mutant palette (see plot_violin_SI.py):
    # experimental structures in grey, WT in off-white/beige, mutants unchanged.
    MUTATION_COLORS = {
        "WT":     "#E8DFC8",
        "E1135K": "#9ACD32",
        "G402S":  "#228B22",
        "I1186T": "#6E3678",
        "Q1060M": "#007A82",
        "8FD7":   "#808080",
        "8HMB":   "#BFBFBF",
    }
    base_labels = sorted(df_long["BaseLabel"].unique())
    fallback_palette = iter(sns.color_palette(
        "husl", n_colors=sum(1 for lbl in base_labels if lbl.split("_")[0] not in MUTATION_COLORS)
    ))
    color_map = {
        lbl: MUTATION_COLORS[lbl.split("_")[0]] if lbl.split("_")[0] in MUTATION_COLORS
             else next(fallback_palette)
        for lbl in base_labels
    }
    type_to_x = {t: i for i, t in enumerate(type_order)}
    offset = 0.15
    rng = np.random.default_rng(0)

    for label in base_labels:
        sub = df_long[df_long["BaseLabel"] == label]
        xs = sub["RMSD_Type"].map(type_to_x).to_numpy(dtype=float)
        xs += np.where(sub["Group"].to_numpy() == "Relaxed", -offset, offset)
        xs += rng.uniform(-0.04, 0.04, size=len(sub))
        # Legend text: rank 1 is the default, so drop its "_R1" suffix
        # (E1135K_R1 -> E1135K); other ranks keep theirs (E1135K_R2).
        ax.scatter(xs, sub["RMSD"], color=color_map[label], s=25, alpha=0.85,
                   edgecolor="black", linewidths=0.4, zorder=3,
                   label=re.sub(r"_R1$", "", label))

    ax.set_xticks(list(type_to_x.values()))
    ax.set_xticklabels(type_order)

    plt.title("Relaxed vs Nonrelaxed RMSD Distributions")
    plt.ylabel("RMSD (Å)")
    plt.xlabel("")

    # Two separate legends: a figure-level one for Model (colored points) and
    # an axes-level one spelling out which half of the split violin is which
    # (the split itself is a shape distinction, not a color one, so this
    # can't be read off the Model legend). Using fig.legend() for one and
    # ax.legend() for the other avoids the second call silently replacing
    # the first (a single Axes can only track one "current" legend).
    handles, labels_ = ax.get_legend_handles_labels()
    fig = plt.gcf()
    fig.legend(
        handles, labels_,
        title="Model",
        bbox_to_anchor=(1.02, 1),
        bbox_transform=ax.transAxes,
        loc="upper left",
    )

    side_handles = [
        Patch(facecolor=half_colors[0], edgecolor="gray", label="Relaxed (left half)"),
        Patch(facecolor=half_colors[1], edgecolor="gray", label="Nonrelaxed (right half)"),
    ]
    ax.legend(
        handles=side_handles,
        loc="upper center",
        bbox_to_anchor=(0.42, -0.12),
        ncol=2,
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    out_png = plots_dir / "rmsd_violin_combined.png"
    plt.savefig(str(out_png), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved combined violin → {out_png}")

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=str(out_dir),
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[str(relaxed_csv), str(nonrelaxed_csv)],
        outputs=[str(out_png)],
        notes=f"relaxed_models={df_relaxed['Model'].nunique()}; nonrelaxed_models={df_nonrelaxed['Model'].nunique()}",
    )


if __name__ == "__main__":
    main()
