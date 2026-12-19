#!/usr/bin/env python3
"""
backfill_overlay_from_timeline.py -- regenerate plot_hbonds.py/plot_hydrophobic.py's
_hbonds_overlay.png/_hydrophobic_overlay.png (the single-model gutter-bar retrofit
added 2026-12-19) for real replicas WITHOUT re-running the full MDAnalysis pipeline
on Stampede3.

export_contact_timeline.py already exported the exact per-frame contact booleans
(<prefix>_contact_timeline.csv) that _timeline_overlay needs -- same (n_frames,
n_res) matrix idata["matrix"] holds, just not previously saved to disk. This reads
those CSVs back into the same idata/times/protein shapes _timeline_overlay expects
and writes the overlay PNGs directly into the existing real per-replica output
directories (run_ben_analysis_capped120.sh's md_analysis_* outputs), alongside the
original _hbonds.png/_hydrophobic.png from that run.

Usage:
    python backfill_overlay_from_timeline.py \\
        --timeline-dir ben_contact_timeline_capped120 \\
        --analysis-dir ben_analysis_capped120
"""
import argparse
import os

import numpy as np
import pandas as pd

from plot_hbonds import _timeline_overlay

TITLES = {
    "H-bond": "Hydrogen Bonds (D-A 3.0-3.5 \u00c5, angle >120\u00b0)",
    "Hydrophobic": "Hydrophobic Contacts (C-C, 3.9-4.5 \u00c5)",
}
SLUG = {"H-bond": "hbonds", "Hydrophobic": "hydrophobic"}


class _FakeRes:
    def __init__(self, resid, resname):
        self.resid = resid
        self.resname = resname


class _FakeProtein:
    def __init__(self, residues):
        self.residues = residues


def build_idata(df, interaction):
    sub = df[df["interaction"] == interaction]
    resids = sorted(sub["resid"].unique())
    times = np.sort(sub["time_ns"].unique())
    n_frames = len(times)

    matrix = np.zeros((n_frames, len(resids)), dtype=bool)
    for ri, resid in enumerate(resids):
        cell = sub[sub["resid"] == resid].sort_values("frame_idx")
        matrix[:, ri] = cell["in_contact"].to_numpy(dtype=bool)

    resname = sub.drop_duplicates("resid").set_index("resid")["resname"].to_dict()
    protein = _FakeProtein([_FakeRes(r, resname.get(r, "?")) for r in resids])
    return dict(matrix=matrix, resids=resids), times, protein


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline-dir", required=True)
    ap.add_argument("--analysis-dir", required=True,
                     help="existing real per-replica output dirs (md_analysis_* outputs) to write into")
    args = ap.parse_args()

    for d in sorted(os.listdir(args.timeline_dir)):
        csv = os.path.join(args.timeline_dir, d, "timeline_contact_timeline.csv")
        if not os.path.isfile(csv):
            continue
        out_dir = os.path.join(args.analysis_dir, d)
        if not os.path.isdir(out_dir):
            print(f"SKIP {d} (no {out_dir})")
            continue

        df = pd.read_csv(csv)
        for interaction in ["H-bond", "Hydrophobic"]:
            idata, times, protein = build_idata(df, interaction)
            path = os.path.join(out_dir, f"md_analysis_{SLUG[interaction]}_overlay.png")
            _timeline_overlay(idata, times, protein, TITLES[interaction], path, show_all=True)


if __name__ == "__main__":
    main()
