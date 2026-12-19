"""
Plot ligand COM trajectory (XY plane) with protein Cα background.
Produces a two-panel figure: full view (left) and zoomed view (right).

Standalone usage:
    python plot_trajectory.py --psf system.psf --dcd traj.dcd --segname BEN
    python plot_trajectory.py --psf system.psf --dcd traj.dcd --segname BEN --output results --stride 5

Importable usage (from orchestrator):
    from plot_trajectory import plot
    plot(com_xy, times, ca, ca_mean_xy, output_prefix="results")
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


# ---------------------------------------------------------------------------
# Core drawing helper (shared by both panels)
# ---------------------------------------------------------------------------

def _draw_panel(ax, com_xy, times, ca, ca_mean_xy, cmap, norm, xlim=None, ylim=None):
    domain_labels = np.array([assign_domain(r) for r in ca.resids])
    for domain in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]:
        mask = domain_labels == domain
        if not mask.any():
            continue
        ax.scatter(
            ca_mean_xy[mask, 0], ca_mean_xy[mask, 1],
            c=VSD_COLORS[domain], s=10, alpha=0.35,
            label=domain, zorder=1, linewidths=0
        )

    for i in range(len(com_xy) - 1):
        ax.plot(
            com_xy[i:i+2, 0], com_xy[i:i+2, 1],
            color=cmap(norm(times[i])), linewidth=1.2, alpha=0.9, zorder=3
        )

    sc = ax.scatter(com_xy[:, 0], com_xy[:, 1], c=times, cmap=cmap, s=10, zorder=4)
    ax.scatter(*com_xy[0],  color="white", s=70, zorder=6,
               label="Start", edgecolors="k", linewidths=0.8)
    ax.scatter(*com_xy[-1], color="black", s=70, zorder=6,
               label="End",   edgecolors="white", linewidths=0.8)

    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    ax.set_aspect("equal")
    return sc


# ---------------------------------------------------------------------------
# Public plot function
# ---------------------------------------------------------------------------

def plot(com_xy, times, ca, ca_mean_xy, output_prefix="md_analysis", pad=20.0):
    cmap = cm.viridis
    norm = Normalize(vmin=times.min(), vmax=times.max())

    zoom_xlim = (com_xy[:, 0].min() - pad, com_xy[:, 0].max() + pad)
    zoom_ylim = (com_xy[:, 1].min() - pad, com_xy[:, 1].max() + pad)

    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.06, 1], wspace=0.35)
    ax_full = fig.add_subplot(gs[0])
    ax_cbar = fig.add_subplot(gs[1])
    ax_zoom = fig.add_subplot(gs[2])

    # left panel — full view
    sc = _draw_panel(ax_full, com_xy, times, ca, ca_mean_xy, cmap, norm)
    ax_full.set_xlabel("X (Å)")
    ax_full.set_ylabel("Y (Å)")
    ax_full.set_title("Full View")

    rect = Rectangle(
        (zoom_xlim[0], zoom_ylim[0]),
        zoom_xlim[1] - zoom_xlim[0],
        zoom_ylim[1] - zoom_ylim[0],
        linewidth=1.5, edgecolor="k", facecolor="none", linestyle="--", zorder=7
    )
    ax_full.add_patch(rect)

    # colorbar between panels
    cbar = fig.colorbar(sc, cax=ax_cbar)
    cbar.set_label("Time (ns)")

    # right panel — zoomed view
    sc = _draw_panel(ax_zoom, com_xy, times, ca, ca_mean_xy, cmap, norm,
                     xlim=zoom_xlim, ylim=zoom_ylim)
    ax_zoom.set_xlabel("X (Å)")
    ax_zoom.set_ylabel("Y (Å)")
    ax_zoom.set_title("Zoomed — Ligand Trajectory Region")

    handles, labels = ax_zoom.get_legend_handles_labels()
    ax_zoom.legend(handles, labels, loc="upper left",
                   bbox_to_anchor=(1.01, 1), borderaxespad=0,
                   framealpha=0.9, markerscale=1.4)

    fig.suptitle("Ligand COM Trajectory with Protein Cα (XY plane)")
    path = f"{output_prefix}_ligand_trajectory.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Plot ligand COM trajectory (XY plane).")
    p.add_argument("--psf",     required=True, help="PSF topology file")
    p.add_argument("--dcd",     required=True, nargs="+", help="DCD trajectory file(s)")
    p.add_argument("--segname", required=True, help="Ligand segname or resname (e.g. BEN)")
    p.add_argument("--output",  default="md_analysis", help="Output filename prefix")
    p.add_argument("--stride",  type=int, default=1, help="Use every Nth frame")
    p.add_argument("--pad",     type=float, default=20.0, help="Zoom padding in Å (default 20)")
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis
    args = _parse_args()
    data = run_full_analysis(args.psf, args.dcd, args.segname, cutoff=6.0, stride=args.stride)
    plot(data["com_xy"], data["times"], data["ca"], data["ca_mean_xy"],
         output_prefix=args.output, pad=args.pad)
