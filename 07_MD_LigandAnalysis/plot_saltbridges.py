"""
Salt bridge / ionic interaction timeline + frequency.

Standalone: python plot_saltbridges.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse


def plot(interaction_data, times, protein, output_prefix="md_analysis"):
    from plot_hbonds import _timeline_and_freq
    _timeline_and_freq(
        interaction_data["saltbridges"], times, protein,
        "Salt Bridges / Ionic (3.2–4.0 Å, opposite charges)",
        f"{output_prefix}_saltbridges.png",
        show_all=False,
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
