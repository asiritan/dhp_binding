"""
Ligand RMSD over time (heavy atoms, vs frame 0, no superposition).

Standalone: python plot_rmsd.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

import plot_style
plot_style.apply()


def plot(extended_data, times, output_prefix="md_analysis"):
    rmsd  = extended_data["rmsd"]
    com_z = extended_data["com_z"]

    # Single color, not colored-by-time: time is already the x-axis in both
    # panels, so a time colormap on top of it was redundant (caught in
    # manuscript review, 2026-12-08).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(times, rmsd, color="tab:blue", linewidth=1.0, marker="o", markersize=3)
    ax1.set_ylabel("RMSD (Å)")
    ax1.set_title("Ligand Heavy-Atom RMSD vs Frame 0")
    ax1.grid(axis="y", linewidth=0.4, alpha=0.5)

    ax2.plot(times, com_z, color="tab:blue", linewidth=1.0, marker="o", markersize=3)
    ax2.set_ylabel("COM Z (Å)")
    ax2.set_xlabel("Time (ns)")
    ax2.set_title("Ligand Center-of-Mass Z Position")
    ax2.grid(axis="y", linewidth=0.4, alpha=0.5)

    path = f"{output_prefix}_rmsd.png"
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
    plot(ext, data["times"], args.output)
