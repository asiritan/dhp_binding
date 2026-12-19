#!/usr/bin/env python3
"""
export_contact_summary.py — per-replica contact-frequency (ALL dynamically-
detected contact residues, not just the curated H-bond/hydrophobic focus
lists) and full interaction-type summary (H-bond, hydrophobic, salt bridge,
pi-stacking, each over its own resid list) written to small CSVs instead of
PNGs.

Companion to export_interaction_occupancy.py (same run_full_analysis +
analyze_interactions pass, same cutoffs/overrides), but broader: occupancy
only covers the curated FOCUS_HBOND_RESIDS/FOCUS_HYDROPHOBIC_RESIDS residues
used by the main-text H-bond-loss figure; this covers everything
plot_contact_frequency.py and plot_interaction_summary.py show per replica,
so results from all 24 replicas (6 systems x 4 reps) can be pulled back from
Stampede3 (where the trajectories live) and averaged/compiled locally
(2026-12-19 session: "contact frequency averaged" + "interaction type
summary averaged across replicates AND compiled into one all-models plot").

Usage: same topology/trajectory args as md_analysis.py --topology/--nc/--native-psf/--segname
    python export_contact_summary.py \\
        --topology topology.pdb --nc step7.*_production.nc \\
        --native-psf step5_input.psf --segname BEN \\
        --system Q1060M_BEN --rep 0 --output-prefix contact_summary/Q1060M_BEN_rep0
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
    p.add_argument("--cutoff", type=float, default=6.0,
                   help="Contact-residue detection / contact-frequency cutoff (default 6.0 A, "
                        "matches plot_contact_frequency.py's default)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--system", required=True, help="e.g. Q1060M_BEN")
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--output-prefix", required=True)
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
    resid_to_name = {res.resid: res.resname for res in data["protein"].residues}

    # 1) Contact frequency: every dynamically-detected contact residue, not
    # just the curated focus lists (mirrors plot_contact_frequency.py).
    freq = (data["dist_matrix"] < args.cutoff).mean(axis=0) * 100
    cf_rows = [
        dict(system=args.system, rep=args.rep, resid=resid,
             resname=resid_to_name.get(resid, "?"), pct_frames=pct, n_frames=n_frames)
        for resid, pct in zip(data["contact_resids"], freq)
    ]

    # 2) Full interaction-type summary: all 4 types, each over its own resid
    # list (mirrors plot_interaction_summary.py).
    is_rows = []
    for itype, key in [("H-bond", "hbonds"), ("Hydrophobic", "hydrophobic"),
                        ("Salt bridge", "saltbridges"), ("Pi-stacking", "pistacking")]:
        d = idata[key]
        resids = d["resids"]
        pct = d["matrix"].mean(axis=0) * 100 if d["matrix"].size else [0.0] * len(resids)
        for resid, p in zip(resids, pct):
            is_rows.append(dict(system=args.system, rep=args.rep, interaction=itype,
                                 resid=resid, resname=resid_to_name.get(resid, "?"),
                                 pct_frames=p, n_frames=n_frames))

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    cf_path = f"{args.output_prefix}_contact_frequency.csv"
    pd.DataFrame(cf_rows).to_csv(cf_path, index=False)
    print(f"Wrote {cf_path} ({len(cf_rows)} rows, {n_frames} frames)")

    is_path = f"{args.output_prefix}_interaction_summary.csv"
    pd.DataFrame(is_rows).to_csv(is_path, index=False)
    print(f"Wrote {is_path} ({len(is_rows)} rows, {n_frames} frames)")


if __name__ == "__main__":
    main()
