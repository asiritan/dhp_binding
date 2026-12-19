"""
Extract 5 single-frame PDB snapshots from one AMBER/CHARMM-GUI apo run
directory: minimization, equilibration, and production (beginning, middle,
end) — for comparing relaxed vs nonrelaxed starting models frame-by-frame
instead of over a full trajectory.

Expects the standard CHARMM-GUI AMBER layout confirmed in the June/Aug-2026
run directories:
    step5_input.parm7 (or .psf)
    step6.0_minimization.rst7
    step6.<N>_equilibration.rst7 / .nc      (N = 1..6 typically)
    step7.<N>_production.rst7 / .nc         (N = 1..however many segments exist)

"Middle" and "end" use each segment's .rst7 restart (single final frame of
that segment, fast to read). "Beginning" reads frame 0 of the FIRST
production .nc so it is a genuinely distinct frame from the equilibration
restart that feeds into it.

IMPORTANT for relaxed vs nonrelaxed / cross-mutant comparisons: pass
--prod-middle-segment and --prod-end-segment explicitly once you know how
many production segments each run has, so "the same middle" / "the same
end" really is the same simulation time point across the models you are
comparing. Left on "auto" they default to the middle and last segment
found in THIS run directory, which may not line up with a run of different
length.

Usage:
    python extract_apo_frames.py \\
        --run-dir /path/to/WT_relaxed_run_dir \\
        --out-dir ./frames \\
        --label WT_relaxed \\
        --prod-middle-segment 144 --prod-end-segment 287
"""

import argparse
import glob
import os
import re

import MDAnalysis as mda

from apo_utils import STAGES


def _find_topology(run_dir):
    for name in ("step5_input.parm7", "step5_input.psf"):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No step5_input.parm7/.psf found in {run_dir}")


def _discover_segments(run_dir, stage_glob):
    """Return sorted list of (N, path) for files like step6.<N>_equilibration.rst7."""
    pattern = os.path.join(run_dir, stage_glob)
    found = []
    for path in glob.glob(pattern):
        m = re.search(r"\.(\d+)_", os.path.basename(path))
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


def _write_pdb(universe, out_path):
    universe.atoms.write(out_path)
    print(f"  Wrote: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="Directory with step5/step6/step7 files")
    p.add_argument("--out-dir", required=True, help="Where to write the 5 extracted PDBs")
    p.add_argument("--label", required=True,
                   help="Filename prefix, e.g. WT_relaxed or E1135K_nonrelaxed")
    p.add_argument("--equil-segment", default="last",
                   help="Equilibration segment N to use ('last' or an integer, default: last)")
    p.add_argument("--prod-begin-segment", type=int, default=1,
                   help="Production segment N whose FIRST frame = 'beginning' (default: 1)")
    p.add_argument("--prod-middle-segment", default="auto",
                   help="Production segment N to use for 'middle' ('auto' = floor(last/2), or an integer)")
    p.add_argument("--prod-end-segment", default="last",
                   help="Production segment N to use for 'end' ('last' or an integer)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    top = _find_topology(args.run_dir)

    equil_segs = _discover_segments(args.run_dir, "step6.*_equilibration.rst7")
    prod_segs  = _discover_segments(args.run_dir, "step7.*_production.rst7")
    if not equil_segs:
        raise RuntimeError(f"No step6.*_equilibration.rst7 found in {args.run_dir}")
    if not prod_segs:
        raise RuntimeError(f"No step7.*_production.rst7 found in {args.run_dir}")

    equil_n_to_path = dict(equil_segs)
    prod_n_to_path  = dict(prod_segs)

    equil_n = max(equil_n_to_path) if args.equil_segment == "last" else int(args.equil_segment)
    prod_last = max(prod_n_to_path)
    prod_middle_n = (prod_last // 2 or 1) if args.prod_middle_segment == "auto" else int(args.prod_middle_segment)
    prod_end_n = prod_last if args.prod_end_segment == "last" else int(args.prod_end_segment)
    prod_begin_n = args.prod_begin_segment

    print(f"Run dir:            {args.run_dir}")
    print(f"Topology:           {top}")
    print(f"Equilibration segs found: {sorted(equil_n_to_path)}  -> using N={equil_n}")
    print(f"Production segs found:    {sorted(prod_n_to_path)[:5]}...{sorted(prod_n_to_path)[-5:]} "
          f"({len(prod_n_to_path)} total)")
    print(f"  beginning <- segment {prod_begin_n} (frame 0 of its .nc)")
    print(f"  middle    <- segment {prod_middle_n} (.rst7)")
    print(f"  end       <- segment {prod_end_n} (.rst7)")

    # ---- minimization ----
    mini_rst = os.path.join(args.run_dir, "step6.0_minimization.rst7")
    u = mda.Universe(top, mini_rst)
    _write_pdb(u, os.path.join(args.out_dir, f"{args.label}_minimization.pdb"))

    # ---- equilibration ----
    u = mda.Universe(top, equil_n_to_path[equil_n])
    _write_pdb(u, os.path.join(args.out_dir, f"{args.label}_equilibration.pdb"))

    # ---- production: beginning (frame 0 of the .nc trajectory) ----
    begin_nc = os.path.join(args.run_dir, f"step7.{prod_begin_n}_production.nc")
    if not os.path.exists(begin_nc):
        raise FileNotFoundError(f"Expected production trajectory not found: {begin_nc}")
    u = mda.Universe(top, begin_nc)
    u.trajectory[0]
    _write_pdb(u, os.path.join(args.out_dir, f"{args.label}_production_begin.pdb"))

    # ---- production: middle (restart = final frame of that segment) ----
    if prod_middle_n not in prod_n_to_path:
        raise FileNotFoundError(f"Production segment {prod_middle_n} not found in {args.run_dir}")
    u = mda.Universe(top, prod_n_to_path[prod_middle_n])
    _write_pdb(u, os.path.join(args.out_dir, f"{args.label}_production_middle.pdb"))

    # ---- production: end (restart = final frame of last segment) ----
    if prod_end_n not in prod_n_to_path:
        raise FileNotFoundError(f"Production segment {prod_end_n} not found in {args.run_dir}")
    u = mda.Universe(top, prod_n_to_path[prod_end_n])
    _write_pdb(u, os.path.join(args.out_dir, f"{args.label}_production_end.pdb"))

    print(f"\nDone — 5 frames written for '{args.label}' "
          f"({', '.join(STAGES)}) to {args.out_dir}")


if __name__ == "__main__":
    main()
