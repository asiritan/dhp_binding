#!/usr/bin/env python3
"""
apo_trajectory_metrics.py — per-replica full-production-trajectory metrics for the
apo (no-ligand) MD set: global protein backbone RMSD, pocket-residue CA RMSD (same
superposition), per-residue CA RMSF, and pocket-residue pairwise min-heavy-atom
distances, all reported against the independently-read simulation time in
frame_times.csv rather than frame index (see extract_apo_trajectory.py, CLAUDE.md).

Contact-specific metrics in 4.5_Analysis/MD-LigandAnalysis (H-bonds, hydrophobic
contacts, salt bridges, ligand RMSF, contact frequency) don't apply here: apo has no
ligand. This is the apo-side analog instead — global/pocket RMSD, RMSF, and
pocket-residue distances over the full production run, per replica.

Input: the output directory of extract_apo_trajectory.py — combined.nc (stripped,
autoimaged), topology.pdb (plain-PDB companion, already in AMBER/tleap residue
numbering — no numbering-restore step needed here, unlike the BEN pipeline;
pocket_distance_matrix/_amber_resid in apo_utils.py already expect that numbering),
frame_times.csv (ground-truth time, read before cpptraj touched anything).

Usage:
    python apo_trajectory_metrics.py \\
        --traj-dir /path/to/WT_NR_R1_rep0 \\
        --variant nonrelaxed \\
        --out-prefix WT_NR_R1_rep0 --out-dir .
"""
import argparse
import os

import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import align, rms

from apo_utils import (
    FOCUS_RESIDS, FOCUS_HBOND_RESIDS, FOCUS_HYDROPHOBIC_RESIDS,
    NATIVE_TO_AMBER_OFFSET, _amber_resid, pairwise_min_distance,
)


def load_times(traj_dir):
    df = pd.read_csv(os.path.join(traj_dir, "frame_times.csv"))
    return df["time_ps"].to_numpy()


def native_resid(amber_resid, variant):
    """Inverse of apo_utils._amber_resid: AMBER-topology resid -> native/literature resid."""
    return amber_resid + NATIVE_TO_AMBER_OFFSET[variant]


def compute_rmsd(u, pocket_amber_resids, stop=None):
    """Backbone RMSD vs frame 0 (already fully unrestrained — see --first-segment in
    extract_apo_trajectory.py), plus pocket-residue CA RMSD under that SAME
    superposition (groupselections reuses the backbone alignment, so pocket RMSD
    reflects local pocket motion, not a separate pocket-only fit masking drift)."""
    pocket_sel = " or ".join(f"(resid {r} and name CA)" for r in pocket_amber_resids)
    r = rms.RMSD(u, u, select="protein and backbone",
                 groupselections=[pocket_sel], ref_frame=0)
    r.run(stop=stop)
    # columns: frame, time(ps, MDAnalysis's own — ignored, frame_times.csv is authoritative),
    # rmsd(select), rmsd(groupselections[0])
    return r.results.rmsd[:, 2], r.results.rmsd[:, 3]


def compute_residue_rmsf(u, variant, stop=None):
    """Per-residue CA RMSF after aligning the trajectory to its own average
    structure (the standard approach — unaligned RMSF conflates global drift with
    local fluctuation). The average structure and alignment are computed only over
    the first `stop` frames, so a truncated window's RMSF reflects fluctuation
    within that window, not one biased by an average pulled from later frames."""
    protein_ca = u.select_atoms("protein and name CA")
    avg = align.AverageStructure(u, u, select="protein and name CA", ref_frame=0).run(stop=stop)
    align.AlignTraj(u, avg.results.universe, select="protein and name CA",
                    in_memory=True).run(stop=stop)
    rmsf = rms.RMSF(protein_ca).run(stop=stop)
    amber_resids = protein_ca.resids
    return pd.DataFrame({
        "resid_native": [native_resid(r, variant) for r in amber_resids],
        "resid_amber": amber_resids,
        "resname": protein_ca.resnames,
        "rmsf_ca_A": rmsf.results.rmsf,
        "is_focus_hbond": [r in FOCUS_HBOND_RESIDS for r in
                            (native_resid(r, variant) for r in amber_resids)],
        "is_focus_hydrophobic": [r in FOCUS_HYDROPHOBIC_RESIDS for r in
                                  (native_resid(r, variant) for r in amber_resids)],
    })


def compute_pocket_distances(u, variant, times, stop=None):
    """Pairwise min-heavy-atom distance for every FOCUS_RESIDS pair, every frame —
    long format, reusing apo_utils.pairwise_min_distance (same selection logic as the
    single-frame pub_frames analysis) but with atom groups precomputed once outside
    the frame loop rather than re-selected per pair per frame."""
    resids = FOCUS_RESIDS
    groups = {r: u.select_atoms(f"resid {_amber_resid(r, variant)} and not name H*")
              for r in resids}
    pairs = [(a, b) for i, a in enumerate(resids) for b in resids[i + 1:]]
    rows = []
    from MDAnalysis.analysis import distances
    for frame_idx, _ in enumerate(u.trajectory[:stop]):
        t = times[frame_idx]
        for a, b in pairs:
            ga, gb = groups[a], groups[b]
            if len(ga) == 0 or len(gb) == 0:
                d = np.nan
            else:
                d = float(distances.distance_array(ga.positions, gb.positions,
                                                     box=u.dimensions).min())
            rows.append((frame_idx, t, a, b, d))
    return pd.DataFrame(rows, columns=["frame_index", "time_ps",
                                        "resid_a_native", "resid_b_native", "distance_A"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj-dir", required=True,
                     help="extract_apo_trajectory.py output dir: combined.nc, "
                          "topology.pdb, frame_times.csv")
    ap.add_argument("--variant", required=True, choices=["nonrelaxed", "relaxed"])
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--max-time-ns", type=float, default=None,
                     help="Truncate to frames with time <= this many ns (production-start-"
                          "relative values from frame_times.csv, e.g. a replica's own "
                          "clock reads ~82 ns at the first production frame -- pass the "
                          "absolute value, e.g. 115, not an offset). Used to give every "
                          "replica/system a common analysis window for fair RMSD/RMSF/"
                          "pocket-distance comparison, since raw production lengths differ "
                          "(see CLAUDE.md) -- picked as the minimum end time across all "
                          "replicas being compared, confirmed 2026-12-08.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    topology = os.path.join(args.traj_dir, "topology.pdb")
    trajectory = os.path.join(args.traj_dir, "combined.nc")
    times = load_times(args.traj_dir)

    u = mda.Universe(topology, trajectory)
    if len(u.trajectory) != len(times):
        raise ValueError(f"Frame count mismatch: combined.nc has {len(u.trajectory)} "
                          f"frames but frame_times.csv has {len(times)} rows.")
    print(f"Loaded {len(u.trajectory)} frames, {len(u.atoms)} atoms.")

    n_frames = len(times)
    if args.max_time_ns is not None:
        cutoff_ps = args.max_time_ns * 1000.0
        n_frames = int(np.sum(times <= cutoff_ps))
        if n_frames == 0:
            raise ValueError(f"--max-time-ns {args.max_time_ns} excludes every frame "
                              f"(first frame is at {times[0] / 1000.0:.3f} ns).")
        print(f"Truncating to time <= {args.max_time_ns} ns: {n_frames}/{len(times)} frames "
              f"(up to {times[n_frames - 1] / 1000.0:.3f} ns).")
        times = times[:n_frames]

    pocket_amber_resids = [_amber_resid(r, args.variant) for r in FOCUS_RESIDS]

    print("Computing RMSD (global backbone + pocket CA, same superposition)...")
    rmsd_backbone, rmsd_pocket = compute_rmsd(u, pocket_amber_resids, stop=n_frames)
    rmsd_df = pd.DataFrame({
        "frame_index": np.arange(len(times)),
        "time_ps": times,
        "rmsd_backbone_A": rmsd_backbone,
        "rmsd_pocket_ca_A": rmsd_pocket,
    })
    rmsd_path = os.path.join(args.out_dir, f"{args.out_prefix}_rmsd.csv")
    rmsd_df.to_csv(rmsd_path, index=False)
    print(f"Wrote {rmsd_path}")

    print("Computing per-residue CA RMSF (aligned to average structure)...")
    rmsf_df = compute_residue_rmsf(u, args.variant, stop=n_frames)
    rmsf_path = os.path.join(args.out_dir, f"{args.out_prefix}_rmsf.csv")
    rmsf_df.to_csv(rmsf_path, index=False)
    print(f"Wrote {rmsf_path}")

    # AlignTraj above modified u's coordinates in place (in_memory=True); reload
    # fresh so pocket distances are computed on the real (unaligned) trajectory —
    # pairwise distances are translation/rotation-invariant per pair, but reloading
    # avoids any doubt about which transform state the universe is in.
    u = mda.Universe(topology, trajectory)

    print("Computing pocket-residue pairwise distances over time...")
    dist_df = compute_pocket_distances(u, args.variant, times, stop=n_frames)
    dist_path = os.path.join(args.out_dir, f"{args.out_prefix}_pocket_distances.csv")
    dist_df.to_csv(dist_path, index=False)
    print(f"Wrote {dist_path}")

    print("Done.")


if __name__ == "__main__":
    main()
