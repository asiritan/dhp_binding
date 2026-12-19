#!/usr/bin/env python3
"""
export_rmsd_rmsf.py — per-replica global protein backbone RMSD, ligand
heavy-atom RMSD, pocket-residue (focus) CA RMSF, and ligand heavy-atom RMSF,
written to CSVs instead of plots.

Companion to md_analysis.py's rmsd/rmsf_pocket/rmsf_ligand plots: reuses the
same run_full_analysis + run_extended_analysis pass, adds a protein backbone
RMSD vs frame 0 (not computed anywhere in the existing BEN pipeline — only
ligand RMSD was), and fixes the pocket RMSF selection to the same
FOCUS_HBOND_RESIDS/FOCUS_HYDROPHOBIC_RESIDS used by the apo side
(apo_utils.py) rather than each system's own auto-detected contact_resids, so
replicate-averaged comparison plots can be built across all BEN systems the
same way apo_replicate_comparison.py does for the apo set. Only CSVs are
written — no PNGs — so results from many replicas can be pulled back from
Stampede3 (where the trajectories live) and aggregated locally.

run_extended_analysis (md_utils.py) reads raw, unaligned positions for
ligand/pocket RMSF and ligand RMSD, so this script superposes the whole
trajectory onto frame 0 by protein backbone first (in memory) before calling
it — otherwise those values are dominated by the membrane protein's overall
drift/rotation in the box, not local flexibility (confirmed 2026-12-17: flat
~3-4A RMSF across every pocket residue regardless of position, before this
fix).

Usage: same topology/trajectory args as md_analysis.py --topology/--nc/--native-psf/--segname
    python export_rmsd_rmsf.py \\
        --topology topology.pdb --nc step7.*_production.nc \\
        --native-psf step5_input.psf --segname BEN \\
        --system Q1060M_BEN --rep 0 --out-dir rmsd_rmsf/Q1060M_BEN_rep0
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from MDAnalysis.analysis import align, rms

from md_utils import run_full_analysis, run_extended_analysis

FOCUS_HBOND_RESIDS_DEFAULT = [1056, 1060, 1132]
FOCUS_HYDROPHOBIC_RESIDS_DEFAULT = [1046, 1049, 1053, 1129, 1178, 1181, 1509, 1513]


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
    p.add_argument("--out-dir", required=True)
    p.add_argument("--hbond-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HBOND_RESIDS, e.g. for 8FD7's different numbering.")
    p.add_argument("--hydrophobic-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HYDROPHOBIC_RESIDS, same reason as --hbond-resids.")
    return p.parse_args()


def main():
    args = parse_args()
    trajectory = sorted(args.nc, key=_segment_number)
    hbond_resids = args.hbond_resids or FOCUS_HBOND_RESIDS_DEFAULT
    hydro_resids = args.hydrophobic_resids or FOCUS_HYDROPHOBIC_RESIDS_DEFAULT
    focus_resids = sorted(set(hbond_resids) | set(hydro_resids))

    data = run_full_analysis(args.topology, trajectory, args.segname, args.cutoff, args.stride,
                              native_psf=args.native_psf)
    u = data["u"]
    times = data["times"]

    # run_extended_analysis reads raw (unaligned) positions for ligand/pocket
    # RMSF and ligand RMSD -- superpose the whole trajectory onto frame 0 by
    # protein backbone first, in memory, so those raw positions reflect only
    # local motion, not the membrane protein's overall drift/rotation in the
    # box. rms.RMSD below does its own internal fit regardless, so this has
    # no effect on the backbone RMSD value.
    print("Superposing trajectory onto frame 0 (protein backbone)...")
    align.AlignTraj(u, u, select="protein and backbone", in_memory=True).run()

    print("Computing protein backbone RMSD vs frame 0...")
    r = rms.RMSD(u, u, select="protein and backbone", ref_frame=0)
    r.run(step=args.stride)
    backbone_rmsd = r.results.rmsd[:, 2]

    print(f"Computing pocket RMSF ({len(focus_resids)} focus residues) + ligand RMSD/RMSF...")
    ext = run_extended_analysis(u, data["ligand"], data["protein"], focus_resids, times, args.stride)

    os.makedirs(args.out_dir, exist_ok=True)

    n = min(len(times), len(backbone_rmsd), len(ext["rmsd"]))
    rmsd_df = pd.DataFrame({
        "frame_index": np.arange(n),
        "time_ns": times[:n],
        "rmsd_backbone_A": backbone_rmsd[:n],
        "rmsd_ligand_A": ext["rmsd"][:n],
    })
    rmsd_path = os.path.join(args.out_dir, "rmsd.csv")
    rmsd_df.to_csv(rmsd_path, index=False)
    print(f"Wrote {rmsd_path}")

    rmsf_df = pd.DataFrame({
        "resid": ext["rmsf_pocket"]["resids"],
        "resname": ext["rmsf_pocket"]["resnames"],
        "rmsf_ca_A": ext["rmsf_pocket"]["values"],
        "is_focus_hbond": [rid in hbond_resids for rid in ext["rmsf_pocket"]["resids"]],
        "is_focus_hydrophobic": [rid in hydro_resids for rid in ext["rmsf_pocket"]["resids"]],
    })
    rmsf_path = os.path.join(args.out_dir, "rmsf_pocket.csv")
    rmsf_df.to_csv(rmsf_path, index=False)
    print(f"Wrote {rmsf_path}")

    rmsf_lig_df = pd.DataFrame({
        "atom_name": ext["rmsf_ligand"]["names"],
        "element": ext["rmsf_ligand"]["elements"],
        "rmsf_A": ext["rmsf_ligand"]["values"],
    })
    rmsf_lig_path = os.path.join(args.out_dir, "rmsf_ligand.csv")
    rmsf_lig_df.to_csv(rmsf_lig_path, index=False)
    print(f"Wrote {rmsf_lig_path}")


if __name__ == "__main__":
    main()
