#!/usr/bin/env python3
"""
make_companion_pdb.py — Stampede3-side (cpptraj on PATH, AmberTools25 env):
write a single-frame plain-PDB companion topology for a Chamber-style/CHARMM36
AMBER parm7, so MDAnalysis (which refuses to parse Chamber-style prmtop files
outright — confirmed in the psf-vs-parm7 pilot cross-check, 2026-12-07) can
load (companion.pdb, *.nc) instead of (step5_input.parm7, *.nc).

No stripping or autoimaging is applied: the BEN --parm7/--nc path in
md_analysis.py loads the raw, unstripped production segments (same atom set
the existing psf+dcd pipeline sees), so the companion topology must match
that atom count/order exactly. Frame 1 of whichever segment you point at only
supplies coordinates for the PDB; topology (atom name/order/count) is
identical across every frame and every segment sharing this parm7.

Usage:
    python make_companion_pdb.py --parm7 step5_input.parm7 \\
        --nc step7.1_production.nc --out topology.pdb
"""
import argparse
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parm7", required=True, help="Chamber-style AMBER topology")
    ap.add_argument("--nc", required=True,
                     help="any one .nc segment sharing this topology "
                          "(equilibration or production; only frame 1 is read)")
    ap.add_argument("--out", required=True, help="output companion .pdb path")
    args = ap.parse_args()

    if not os.path.exists(args.parm7):
        sys.exit(f"No such file: {args.parm7}")
    if not os.path.exists(args.nc):
        sys.exit(f"No such file: {args.nc}")

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    in_path = args.out + ".in"
    log_path = args.out + ".log"
    with open(in_path, "w") as f:
        f.write(f"parm {args.parm7}\n")
        f.write(f"trajin {args.nc} 1 1\n")
        f.write(f"trajout {args.out} pdb\n")
        f.write("run\n")
    print(f"Wrote {in_path}; running cpptraj...")

    with open(log_path, "w") as log:
        result = subprocess.run(["cpptraj", "-i", in_path], stdout=log,
                                 stderr=subprocess.STDOUT)
    if result.returncode != 0:
        sys.exit(f"cpptraj failed (exit {result.returncode}); see {log_path}")

    print(f"Done. {args.out}\n{in_path}\n{log_path}")


if __name__ == "__main__":
    main()
