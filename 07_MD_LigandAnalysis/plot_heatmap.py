"""
Plot ligand–residue min distance heatmap (residue × time).

Standalone usage:
    python plot_heatmap.py --psf system.psf --dcd traj.dcd --segname BEN
    python plot_heatmap.py --psf system.psf --dcd traj.dcd --segname BEN --cutoff 8.0

Importable usage (from orchestrator):
    from plot_heatmap import plot
    plot(dist_matrix, times, contact_resids, protein, output_prefix="results", cutoff=6.0)
"""

import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


# ---------------------------------------------------------------------------
# Public plot function
# ---------------------------------------------------------------------------

def plot(dist_matrix, times, contact_resids, protein, output_prefix="md_analysis", cutoff=6.0):
    resid_to_name = {res.resid: res.resname for res in protein.residues}
    ylabels = [f"{resid_to_name.get(r, '?')}{r}" for r in contact_resids]

    fig_h = max(5, len(contact_resids) * 0.35 + 3)
    fig, (ax, ax_cbar) = plt.subplots(
        2, 1, figsize=(12, fig_h),
        gridspec_kw={"height_ratios": [1, 0.04], "hspace": 0.25}
    )

    im = ax.imshow(
        dist_matrix.T,
        aspect="auto",
        origin="lower",
        extent=[times.min(), times.max(), -0.5, len(contact_resids) - 0.5],
        cmap="viridis_r",
        vmin=0,
        vmax=cutoff,
        interpolation="nearest"
    )

    # colorbar along the bottom — keeps right side free for the legend
    cbar = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
    cbar.set_label("Min distance to ligand (Å)")

    # y-tick labels colored by domain; stays smaller than the shared base
    # size deliberately since this axis can carry many contact residues.
    ax.set_yticks(range(len(contact_resids)))
    ax.set_yticklabels(ylabels, fontsize=9)
    for tick, resid in zip(ax.get_yticklabels(), contact_resids):
        tick.set_color(VSD_COLORS[assign_domain(resid)])

    # legend — all domains always shown, outside upper right
    patches = [
        mpatches.Patch(color=VSD_COLORS[d], label=d)
        for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]
    ]
    ax.legend(handles=patches, loc="upper left",
              bbox_to_anchor=(1.01, 1), borderaxespad=0,
              framealpha=0.9, title="Domain")

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Protein residue")
    ax.set_title(f"Ligand–Residue Min Distance over Time (cutoff {cutoff} Å)")

    path = f"{output_prefix}_distance_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Plot ligand–residue distance heatmap.")
    p.add_argument("--psf",     required=True, help="PSF topology file")
    p.add_argument("--dcd",     required=True, nargs="+", help="DCD trajectory file(s)")
    p.add_argument("--segname", required=True, help="Ligand segname or resname (e.g. BEN)")
    p.add_argument("--cutoff",  type=float, default=6.0,
                   help="Distance cutoff in Å (default: 6.0)")
    p.add_argument("--output",  default="md_analysis", help="Output filename prefix")
    p.add_argument("--stride",  type=int, default=1, help="Use every Nth frame")
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis
    args = _parse_args()
    data = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    plot(data["dist_matrix"], data["times"], data["contact_resids"], data["protein"],
         output_prefix=args.output, cutoff=args.cutoff)
