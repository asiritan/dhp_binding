"""
Per-atom RMSF of ligand heavy atoms (colored by element).

Standalone: python plot_rmsf_ligand.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()

from md_utils import elem_color


def plot(extended_data, output_prefix="md_analysis"):
    d      = extended_data["rmsf_ligand"]
    values = d["values"]
    names  = d["names"]
    elems  = d["elements"]
    colors = [elem_color(e) for e in elems]

    # Sort by RMSF descending for readability
    order  = np.argsort(values)[::-1]
    values = values[order]
    names  = names[order]
    colors = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(8, len(names)*0.35+2), 5))
    bars = ax.bar(range(len(names)), values, color=colors, edgecolor="k", linewidth=0.4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("RMSF (Å)")
    ax.set_title("Ligand Heavy-Atom RMSF")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    # Build legend: one entry per unique element, preserving first-seen order
    import matplotlib.patches as mpatches
    seen_elems = {}
    for el in elems[order]:
        if el not in seen_elems:
            seen_elems[el] = elem_color(el)
    patches = [mpatches.Patch(color=col, label=el) for el, col in seen_elems.items()]
    ax.legend(handles=patches, title="Element",
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_rmsf_ligand.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--psf",     required=True)
    p.add_argument("--dcd",     required=True, nargs="+")
    p.add_argument("--segname", required=True)
    p.add_argument("--cutoff",  type=float, default=6.0)
    p.add_argument("--output",  default="md_analysis")
    p.add_argument("--stride",  type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis, run_extended_analysis
    args  = _parse_args()
    data  = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    ext   = run_extended_analysis(data["u"], data["ligand"], data["protein"],
                                  data["contact_resids"], data["times"], args.stride)
    plot(ext, args.output)
