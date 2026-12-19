"""
Pi-stacking / pi-cation: ring center distance + ring normal angle over time.
Face-to-face (angle <30°) and T-shaped (angle >60°) are labeled separately.

Standalone: python plot_pistacking.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import matplotlib.cm as cm

import plot_style
plot_style.apply()

from md_utils import VSD_COLORS, assign_domain


def plot(interaction_data, contact_resids, times, protein, output_prefix="md_analysis"):
    pis     = interaction_data["pistacking"]
    pi_res  = pis["resids"]
    dists   = pis["distances"]    # (n_frames, n_pi)
    angles  = pis["angles"]       # (n_frames, n_pi)
    types   = pis["types"]        # (n_frames, n_pi)

    if not pi_res:
        print("  No aromatic residues in contact set — skipping pi-stacking plot.")
        return

    resid_to_name = {res.resid: res.resname for res in protein.residues}
    labels = [f"{resid_to_name.get(r,'?')}{r}" for r in pi_res]
    n_pi   = len(pi_res)

    fig, axes = plt.subplots(n_pi, 2, figsize=(14, max(4, n_pi * 2.5)),
                              sharex=True, squeeze=False)

    cmap = cm.viridis
    norm = Normalize(vmin=times.min(), vmax=times.max())

    for i, (resid, label) in enumerate(zip(pi_res, labels)):
        ax_d, ax_a = axes[i]
        d = dists[:, i]
        a = angles[:, i]
        valid = ~np.isnan(d)

        color = VSD_COLORS[assign_domain(resid)]

        # Distance panel
        ax_d.plot(times, d, color=color, linewidth=0.8, alpha=0.7)
        ax_d.axhline(4.5, color="gray", linewidth=0.6, linestyle="--")
        ax_d.axhline(6.0, color="gray", linewidth=0.6, linestyle="--")
        # Per-panel title/label sizes stay slightly below the shared base
        # size deliberately: one row per aromatic residue, several rows deep.
        ax_d.set_ylabel("Dist (Å)", fontsize=10)
        ax_d.set_ylim(0, 8)
        ax_d.set_title(f"{label} — ring center distance", fontsize=10)

        # Angle panel — colored dots by type
        type_colors = {"face-to-face": "#0072B2", "T-shaped": "#E69F00",
                       "intermediate": "#009E73", "": "none"}
        for t_name, t_col in type_colors.items():
            if t_name == "":
                continue
            mask = (types[:, i] == t_name) & valid
            if mask.any():
                ax_a.scatter(times[mask], a[mask], c=t_col, s=6, alpha=0.7,
                             label=t_name, linewidths=0)
        ax_a.axhline(30, color="gray", linewidth=0.6, linestyle="--")
        ax_a.axhline(60, color="gray", linewidth=0.6, linestyle="--")
        ax_a.set_ylabel("Angle (°)", fontsize=10)
        ax_a.set_ylim(0, 95)
        ax_a.set_title(f"{label} — ring normal angle", fontsize=10)
        if i == 0:
            ax_a.legend(fontsize=9, loc="upper left",
                        bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9)

    for ax in axes[-1]:
        ax.set_xlabel("Time (ns)", fontsize=11)

    fig.suptitle("Pi-stacking / Pi-cation Interactions")
    fig.tight_layout()
    path = f"{output_prefix}_pistacking.png"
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
    from md_utils import run_full_analysis, analyze_interactions
    args  = _parse_args()
    data  = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    idata = analyze_interactions(data["u"], data["ligand"], data["protein"],
                                 data["contact_resids"], data["times"], args.stride)
    plot(idata, data["contact_resids"], data["times"], data["protein"], args.output)
