#!/usr/bin/env python3
"""
rename_receptors.py

Renames AutoDock/AlphaFold PDB files to a standardized format:
  {MUTATION}_R_{R#}.pdb   for relaxed structures
  {MUTATION}_NR_{R#}.pdb  for non-relaxed structures

Supported input formats:
  E1135K_relaxed_rank_001_seed_023.pdb   → E1135K_R_R1.pdb
  E1135K_rank_001_model_4_cut.pdb        → E1135K_NR_R1.pdb
  WT_relaxed_rank_002_seed_024.pdb       → WT_R_R2.pdb

Usage:
  python rename_receptors.py              # dry run (preview only)
  python rename_receptors.py --apply      # actually rename files
  python rename_receptors.py --dir /path  # specify directory (default: current)
"""

import os
import re
import argparse


def parse_pdb_filename(filename):
    """
    Parse a PDB filename and extract mutation, relaxed status, and rank.
    Returns (mutation, is_relaxed, rank_num) or None if unrecognised.
    """
    if filename.endswith(".pdb.pdb"):
        stem = filename[:-8]       # strip double extension
    elif filename.endswith(".pdb"):
        stem = filename[:-4]
    else:
        return None

    # Pattern 1: {MUTATION}_relaxed_rank_{###}_seed_{###}
    #   e.g. E1135K_relaxed_rank_001_seed_023
    m = re.match(r"^([A-Za-z0-9]+)_relaxed_rank_(\d+)_seed_\d+$", stem)
    if m:
        mutation = m.group(1)
        rank = int(m.group(2))
        return mutation, True, rank

    # Pattern 2: {MUTATION}_rank_{###}_model_{#}[_cut]
    #   e.g. E1135K_rank_001_model_4_cut  or  E1135K_rank_001_model_4
    m = re.match(r"^([A-Za-z0-9]+)_rank_(\d+)_model_\d+(?:_cut)?$", stem)
    if m:
        mutation = m.group(1)
        rank = int(m.group(2))
        return mutation, False, rank

    # Pattern 3: {MUTATION}_rank_{###}_seed_{###}  (non-relaxed with seed)
    m = re.match(r"^([A-Za-z0-9]+)_rank_(\d+)_seed_\d+$", stem)
    if m:
        mutation = m.group(1)
        rank = int(m.group(2))
        return mutation, False, rank

    return None


def build_new_name(mutation, is_relaxed, rank):
    """Construct the standardized output filename."""
    r_tag = "R" if is_relaxed else "NR"
    return f"{mutation}_{r_tag}_R{rank}.pdb"


def collect_renames(directory):
    """
    Walk the directory and collect (old_path, new_path) pairs for all
    PDB files that match a known pattern.
    """
    renames = []
    skipped = []

    pdb_files = sorted(
        f for f in os.listdir(directory) if f.endswith(".pdb")
    )

    for fname in pdb_files:
        result = parse_pdb_filename(fname)
        if result is None:
            skipped.append(fname)
            continue

        mutation, is_relaxed, rank = result
        new_name = build_new_name(mutation, is_relaxed, rank)
        old_path = os.path.join(directory, fname)
        new_path = os.path.join(directory, new_name)
        renames.append((old_path, new_path, fname, new_name))

    return renames, skipped


def print_plan(renames, skipped):
    """Pretty-print the rename plan."""
    if renames:
        max_old = max(len(r[2]) for r in renames)
        print(f"\n{'OLD NAME':<{max_old}}   {'NEW NAME'}")
        print("-" * (max_old + 3 + 40))
        for _, _, old, new in renames:
            print(f"{old:<{max_old}}  →  {new}")

    if skipped:
        print(f"\nSkipped (unrecognised pattern):")
        for f in skipped:
            print(f"  {f}")

    print(f"\nTotal: {len(renames)} file(s) to rename, {len(skipped)} skipped.")


def apply_renames(renames):
    """Perform the actual file renames, checking for collisions."""
    conflicts = [
        (old, new) for old, new, _, _ in renames if os.path.exists(new)
    ]
    if conflicts:
        print("\nConflicts detected — these targets already exist:")
        for old, new in conflicts:
            print(f"  {old}  →  {new}  [SKIPPED]")

    success = 0
    for old, new, old_name, new_name in renames:
        if os.path.exists(new):
            continue
        os.rename(old, new)
        print(f"  Renamed: {old_name}  →  {new_name}")
        success += 1

    print(f"\nDone. {success} file(s) renamed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true",
                        help="Actually rename files (default is dry-run preview)")
    parser.add_argument("--dir", default=".",
                        help="Directory containing PDB files (default: current directory)")
    args = parser.parse_args()

    directory = os.path.abspath(args.dir)
    if not os.path.isdir(directory):
        print(f"Error: '{directory}' is not a valid directory.")
        return

    print(f"Directory : {directory}")
    print(f"Mode      : {'APPLY (renaming files)' if args.apply else 'DRY RUN (preview only)'}")

    renames, skipped = collect_renames(directory)

    if not renames:
        print("\nNo matching PDB files found.")
        if skipped:
            print_plan([], skipped)
        return

    print_plan(renames, skipped)

    if args.apply:
        print()
        apply_renames(renames)
    else:
        print("\nRun with --apply to perform the renames.")


if __name__ == "__main__":
    main()