#!/usr/bin/env python3
"""
extract_apo_trajectory.py — Stampede3-side (run inside the AmberTools25 conda env,
cpptraj must be on PATH): concatenate one apo replica's production segments into a
single stripped, autoimaged trajectory, plus an independently-read raw-time CSV.

Time comes straight from each segment's own NetCDF 'time' variable (read before
cpptraj ever touches the files), not from frame-index arithmetic — some restored
runs have 2-3 fewer frames than expected per segment (see CLAUDE.md), so trusting
a tool's internal frame count instead of the stored time would silently misalign
the time axis for exactly those replicas.

Usage:
    python extract_apo_trajectory.py \\
        --replica-dir /work2/10733/asiritanapivat/MD_R1_Nonrelaxed_03-2026/WT_NR_R1/0 \\
        --out-dir $SCRATCH/apo_traj/WT_NR_R1_rep0 \\
        --first-segment 81

Writes into --out-dir:
    combined.nc       stripped (:WAT,TIP3,POT,CLA,SOD,K+,Na+,Cl- removed), autoimaged
    topology.pdb      single-frame (frame 1 of combined.nc) plain-PDB companion topology —
                       MDAnalysis can't parse step5_input.parm7 directly (it's a Chamber-style
                       /CHARMM36 prmtop; see pilot cross-check, 2026-12-07), so downstream
                       analysis should load (topology.pdb, combined.nc), not (parm7, combined.nc)
    combined.in       the cpptraj input used (kept for the record, per project convention)
    combined.log      cpptraj stdout/stderr
    frame_times.csv   frame_index,time_ps — ground truth, independent of cpptraj
"""
import argparse
import glob
import os
import re
import subprocess
import sys

from scipy.io import netcdf_file


def segment_number(path):
    m = re.search(r"step7\.(\d+)_production\.nc$", os.path.basename(path))
    return int(m.group(1)) if m else None


def find_segments(replica_dir, first_segment):
    paths = glob.glob(os.path.join(replica_dir, "step7.*_production.nc"))
    numbered = [(segment_number(p), p) for p in paths]
    numbered = [(n, p) for n, p in numbered if n is not None and n >= first_segment]
    numbered.sort(key=lambda t: t[0])
    return [p for _, p in numbered]


def raw_times(path):
    ds = netcdf_file(path, "r")
    return ds.variables["time"][:].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replica-dir", required=True,
                     help="dir with step5_input.parm7 + step7.N_production.nc")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--first-segment", type=int, default=81,
                     help="first production segment to include (default 81: first "
                          "fully unrestrained segment per the lateral-restraint "
                          "release schedule confirmed from the .cmd job scripts — "
                          "override to include the still-restrained early segments)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    parm7 = os.path.join(args.replica_dir, "step5_input.parm7")
    if not os.path.exists(parm7):
        sys.exit(f"No step5_input.parm7 in {args.replica_dir}")

    segments = find_segments(args.replica_dir, args.first_segment)
    if not segments:
        sys.exit(f"No step7.N_production.nc segments >= {args.first_segment} "
                  f"found in {args.replica_dir}")

    # Ground-truth time, read directly from the raw segments before cpptraj ever
    # touches them. A segment whose job was killed right as it started writing
    # leaves a header-only NetCDF file (confirmed on I1186T_NR_R1/0 seg 125 and
    # Q1060M_NR_R1/3 seg 127, both exactly 780 bytes vs ~52MB for a real segment,
    # 2026-12-07) — skip it with a clear warning rather than failing the whole
    # replica; cpptraj would choke on it too, so it's dropped from trajin as well.
    times = []
    good_segments = []
    for seg in segments:
        try:
            seg_times = raw_times(seg)
        except Exception as e:
            print(f"WARNING: skipping unreadable segment {seg} ({e})")
            continue
        times.extend(seg_times)
        good_segments.append(seg)
    segments = good_segments
    if not segments:
        sys.exit("All segments were unreadable — nothing to extract.")
    print(f"Including {len(segments)} segments: "
          f"{segment_number(segments[0])}..{segment_number(segments[-1])}")
    times_csv = os.path.join(args.out_dir, "frame_times.csv")
    with open(times_csv, "w") as f:
        f.write("frame_index,time_ps\n")
        for i, t in enumerate(times):
            f.write(f"{i},{t}\n")
    print(f"Wrote {times_csv} ({len(times)} frames)")

    combined_nc = os.path.join(args.out_dir, "combined.nc")
    companion_pdb = os.path.join(args.out_dir, "topology.pdb")
    in_path = os.path.join(args.out_dir, "combined.in")
    log_path = os.path.join(args.out_dir, "combined.log")
    with open(in_path, "w") as f:
        f.write(f"parm {parm7}\n")
        for seg in segments:
            f.write(f"trajin {seg}\n")
        f.write("strip :WAT,TIP3,POT,CLA,SOD,K+,Na+,Cl-\n")
        f.write("autoimage\n")
        f.write(f"trajout {combined_nc}\n")
        # Chamber-style parm7 can't be loaded by MDAnalysis directly (see docstring);
        # frame 1 of the same stripped/autoimaged stream becomes the companion topology,
        # so its atom order is guaranteed to match combined.nc exactly.
        f.write(f"trajout {companion_pdb} pdb onlyframes 1\n")
        f.write("run\n")
    print(f"Wrote {in_path}; running cpptraj...")

    with open(log_path, "w") as log:
        result = subprocess.run(["cpptraj", "-i", in_path], stdout=log,
                                 stderr=subprocess.STDOUT)
    if result.returncode != 0:
        sys.exit(f"cpptraj failed (exit {result.returncode}); see {log_path}")

    print(f"Done. {combined_nc}\n{companion_pdb}\n{in_path}\n{log_path}\n{times_csv}")
    if len(times) == 0:
        sys.exit("times.csv is empty — something is wrong, do not trust combined.nc")


if __name__ == "__main__":
    main()
