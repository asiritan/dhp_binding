"""
Hydrophobic interaction timeline + frequency.

Standalone: python plot_hydrophobic.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


def plot(interaction_data, times, protein, output_prefix="md_analysis"):
    from plot_hbonds import _timeline_and_freq, _timeline_overlay
    _timeline_and_freq(
        interaction_data["hydrophobic"], times, protein,
        "Hydrophobic Contacts (C–C, 3.9–4.5 Å)",
        f"{output_prefix}_hydrophobic.png",
        show_all=True,
    )
    _timeline_overlay(
        interaction_data["hydrophobic"], times, protein,
        "Hydrophobic Contacts (C–C, 3.9–4.5 Å)",
        f"{output_prefix}_hydrophobic_overlay.png",
        show_all=True,
    )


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
    plot(idata, data["times"], data["protein"], args.output)
