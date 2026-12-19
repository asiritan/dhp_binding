"""
Per-residue Cα RMSF of binding pocket contact residues (colored by domain).

Standalone: python plot_rmsf_pocket.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


def plot(extended_data, output_prefix="md_analysis"):
    d       = extended_data["rmsf_pocket"]
    values  = d["values"]
    resids  = d["resids"]
    resnames= d["resnames"]
    labels  = [f"{rn}{rid}" for rn, rid in zip(resnames, resids)]
    colors  = [VSD_COLORS[assign_domain(r)] for r in resids]

    # Sort by resid
    order  = np.argsort(resids)
    values = values[order]
    labels = [labels[i] for i in order]
    colors = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(10, len(labels)*0.35+2), 5))
    ax.bar(range(len(labels)), values, color=colors, edgecolor="k", linewidth=0.3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("RMSF (Å)")
    ax.set_title("Binding Pocket Residue Cα RMSF")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax.legend(handles=patches, title="Domain",
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_rmsf_pocket.png"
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
