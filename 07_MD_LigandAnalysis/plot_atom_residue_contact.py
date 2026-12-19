"""
Ligand atom × protein residue contact scatter.
Each point = one contact event (frame where distance < cutoff).
Color = time of event (viridis). Shows which atom contacts which residue and WHEN.

Standalone: python plot_atom_residue_contact.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


def plot(extended_data, contact_resids, protein,
         output_prefix="md_analysis", cutoff=5.0):
    ar     = extended_data["atom_residue"]
    t_evt  = ar["times"]
    l_idx  = ar["lig_atom_idxs"]   # index into lig_atom_names
    r_idx  = ar["resid_idxs"]      # index into contact_resids
    atom_names   = ar["lig_atom_names"]
    cr            = ar["contact_resids"]

    if len(t_evt) == 0:
        print("  No atom-residue contact events — try increasing --atom-cutoff.")
        return

    resid_to_name = {res.resid: res.resname for res in protein.residues}
    res_labels = [f"{resid_to_name.get(cr[i],'?')}{cr[i]}" for i in range(len(cr))]
    res_colors = [VSD_COLORS[assign_domain(cr[i])] for i in range(len(cr))]

    # Figure sizing
    n_atoms = len(atom_names)
    n_res   = len(cr)
    fig_w   = max(12, n_atoms * 0.5 + 3)
    fig_h   = max(8,  n_res   * 0.3 + 3)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = cm.viridis
    norm = Normalize(vmin=t_evt.min(), vmax=t_evt.max())
    sc = ax.scatter(l_idx, r_idx, c=t_evt, cmap=cmap, norm=norm,
                    s=6, alpha=0.35, linewidths=0)

    # Axes labels. Tick labels stay smaller than the shared base size
    # deliberately: this axis can carry many ligand atoms/contact residues.
    ax.set_xticks(range(n_atoms))
    ax.set_xticklabels(atom_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_res))
    ax.set_yticklabels(res_labels, fontsize=8)
    for tick, col in zip(ax.get_yticklabels(), res_colors):
        tick.set_color(col)

    ax.set_xlabel("Ligand heavy atom")
    ax.set_ylabel("Protein residue")
    ax.set_title(f"Ligand Atom–Residue Contacts over Time (cutoff {cutoff} Å)")
    ax.set_xlim(-0.5, n_atoms - 0.5)
    ax.set_ylim(-0.5, n_res - 0.5)
    ax.grid(linewidth=0.3, alpha=0.4)

    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Time (ns)")

    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax.legend(handles=patches, title="Domain (y-label)",
              loc="upper left", bbox_to_anchor=(1.08, 1), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_atom_residue_contact.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--psf",         required=True)
    p.add_argument("--dcd",         required=True, nargs="+")
    p.add_argument("--segname",     required=True)
    p.add_argument("--cutoff",      type=float, default=6.0,
                   help="Cutoff for initial contact residue detection")
    p.add_argument("--atom-cutoff", type=float, default=5.0,
                   help="Cutoff for atom-residue contact events (default: 5.0 Å)")
    p.add_argument("--output",      default="md_analysis")
    p.add_argument("--stride",      type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis, run_extended_analysis
    args  = _parse_args()
    data  = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    ext   = run_extended_analysis(data["u"], data["ligand"], data["protein"],
                                  data["contact_resids"], data["times"], args.stride,
                                  atom_contact_cutoff=args.atom_cutoff)
    plot(ext, data["contact_resids"], data["protein"], args.output, args.atom_cutoff)
