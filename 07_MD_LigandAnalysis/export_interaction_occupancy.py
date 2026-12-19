#!/usr/bin/env python3
"""
export_interaction_occupancy.py — per-replica H-bond / hydrophobic-contact
occupancy (% of analyzed frames in contact) for the focus residues, written
to a small CSV instead of a timeline plot.

Companion to md_analysis.py's hbonds/hydrophobic plots: reuses the exact same
run_full_analysis + analyze_interactions pass (same cutoffs, same FOCUS
residue lists unless overridden), but only the summary numbers are written —
no PNGs, no per-frame timelines — so results from many replicas can be pulled
back from Stampede3 (where the trajectories live) and aggregated into a
cross-replica, cross-system summary bar chart locally, without re-reading any
trajectory again. Built for the Q1060M GLN1060 H-bond-loss finding (2026-12
manuscript session), generalized to all focus H-bond/hydrophobic residues.

Usage: same topology/trajectory args as md_analysis.py --topology/--nc/--native-psf/--segname
    python export_interaction_occupancy.py \\
        --topology topology.pdb --nc step7.*_production.nc \\
        --native-psf step5_input.psf --segname BEN \\
        --system Q1060M_BEN --rep 0 --output occupancy/Q1060M_BEN_rep0_occupancy.csv
"""
import argparse
import os
import re

import pandas as pd

from md_utils import run_full_analysis, analyze_interactions


def _segment_number(path):
    m = re.search(r"\.(\d+)_", path)
    return int(m.group(1)) if m else path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", required=True)
    p.add_argument("--nc", required=True, nargs="+")
    p.add_argument("--native-psf", required=True)
    p.add_argument("--segname", required=True)
    p.add_argument("--cutoff", type=float, default=6.0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--system", required=True, help="e.g. Q1060M_BEN")
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--hbond-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HBOND_RESIDS, e.g. for 8FD7's different numbering.")
    p.add_argument("--hydrophobic-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HYDROPHOBIC_RESIDS, same reason as --hbond-resids.")
    return p.parse_args()


def main():
    args = parse_args()
    trajectory = sorted(args.nc, key=_segment_number)

    data = run_full_analysis(args.topology, trajectory, args.segname, args.cutoff, args.stride,
                              native_psf=args.native_psf)

    print("Running interaction analysis (H-bonds + combined pass)...")
    idata = analyze_interactions(
        data["u"], data["ligand"], data["protein"],
        data["contact_resids"], data["times"], args.stride,
        hbond_resids=args.hbond_resids,
        hydrophobic_resids=args.hydrophobic_resids,
    )

    n_frames = len(data["times"])
    rows = []
    for itype in ("hbonds", "hydrophobic"):
        matrix = idata[itype]["matrix"]
        resids = idata[itype]["resids"]
        occ = matrix.mean(axis=0) * 100
        for resid, pct in zip(resids, occ):
            rows.append(dict(system=args.system, rep=args.rep, interaction=itype,
                              resid=resid, occupancy_pct=pct, n_frames=n_frames))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(rows)} rows, {n_frames} frames)")


if __name__ == "__main__":
    main()
