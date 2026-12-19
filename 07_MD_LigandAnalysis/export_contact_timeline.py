#!/usr/bin/env python3
"""
export_contact_timeline.py — per-replica, frame-by-frame H-bond and
hydrophobic contact booleans (the raw (n_frames, n_res) matrices
plot_hbonds.py/plot_hydrophobic.py compute internally but never save),
written to a long-format CSV so the combined "all models, all replicas"
timeline figure can be built locally without re-running MDAnalysis
(2026-12-19 session: "time vs. residue, but across all replicas for all
models").

Companion to export_contact_summary.py (same run_full_analysis +
analyze_interactions pass, same cutoffs/overrides) -- that script saves only
the per-replica SUMMARY (% of frames); this saves the full per-frame
boolean so the combined plot can compute, per residue per model, how many
of that model's 4 replicas are in contact at each time point.

Usage: same topology/trajectory args as export_contact_summary.py
    python export_contact_timeline.py \\
        --topology topology.pdb --nc step7.*_production.nc \\
        --native-psf step5_input.psf --segname BEN \\
        --system Q1060M_BEN --rep 0 --output-prefix contact_timeline/Q1060M_BEN_rep0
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

    print("Running interaction analysis (H-bonds + hydrophobic timelines)...")
    idata = analyze_interactions(
        data["u"], data["ligand"], data["protein"],
        data["contact_resids"], data["times"], args.stride,
        hbond_resids=args.hbond_resids,
        hydrophobic_resids=args.hydrophobic_resids,
    )

    resid_to_name = {res.resid: res.resname for res in data["protein"].residues}
    times = data["times"]

    rows = []
    for itype, key in [("H-bond", "hbonds"), ("Hydrophobic", "hydrophobic")]:
        d = idata[key]
        matrix = d["matrix"]         # (n_frames, n_res) bool
        resids = d["resids"]
        for ri, resid in enumerate(resids):
            for fi, t in enumerate(times):
                rows.append(dict(
                    system=args.system, rep=args.rep, interaction=itype,
                    resid=resid, resname=resid_to_name.get(resid, "?"),
                    frame_idx=fi, time_ns=t, in_contact=bool(matrix[fi, ri]),
                ))

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)
    out_path = f"{args.output_prefix}_contact_timeline.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(rows)} rows, {len(times)} frames)")


if __name__ == "__main__":
    main()
