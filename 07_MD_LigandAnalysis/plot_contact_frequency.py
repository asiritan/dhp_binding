"""
Contact frequency bar chart: % of frames each residue is within cutoff of ligand.

Standalone: python plot_contact_frequency.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


def plot(dist_matrix, contact_resids, times, protein, cutoff=6.0, output_prefix="md_analysis"):
    freq    = (dist_matrix < cutoff).mean(axis=0) * 100
    resid_to_name = {res.resid: res.resname for res in protein.residues}
    labels  = [f"{resid_to_name.get(r,'?')}{r}" for r in contact_resids]
    colors  = [VSD_COLORS[assign_domain(r)] for r in contact_resids]

    # Sort descending by frequency
    order   = np.argsort(freq)[::-1]
    freq    = freq[order]
    labels  = [labels[i] for i in order]
    colors  = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(10, len(labels)*0.35+2), 5))
    ax.bar(range(len(labels)), freq, color=colors, edgecolor="k", linewidth=0.3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("% of frames in contact")
    ax.set_title(f"Residue Contact Frequency (cutoff {cutoff} Å)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax.legend(handles=patches, title="Domain",
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_contact_frequency.png"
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
    from md_utils import run_full_analysis
    args = _parse_args()
    data = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    plot(data["dist_matrix"], data["contact_resids"], data["times"],
         data["protein"], args.cutoff, args.output)
