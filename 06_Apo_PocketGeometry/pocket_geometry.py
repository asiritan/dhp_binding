"""
Compute the focus-residue pocket geometry for ONE extracted frame (a PDB
written by extract_apo_frames.py, or any single-structure PDB).

Since these are apo (no ligand) frames, "contacts" here means pairwise
inter-residue minimum heavy-atom distances among the same curated residues
used for the bound-ligand H-bond / hydrophobic analysis (see apo_utils.py),
not residue-ligand contacts. This gives a "pocket geometry fingerprint" you
can diff across stages, relaxed vs nonrelaxed, and mutants.

Usage:
    python pocket_geometry.py --pdb frames/WT_relaxed_production_end.pdb \\
        --out frames/WT_relaxed_production_end_distances.csv
"""

import argparse
import csv

from apo_utils import FOCUS_RESIDS, load_single_frame, pocket_distance_matrix, resid_label


def run(pdb_path, out_csv):
    u = load_single_frame(pdb_path)
    mat, resids = pocket_distance_matrix(u, FOCUS_RESIDS)
    labels = [resid_label(r, u) for r in resids]

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for i, label in enumerate(labels):
            w.writerow([label] + [f"{mat[i, j]:.2f}" for j in range(len(labels))])
    print(f"Wrote: {out_csv}")

    # Flag anything closer than 4.0 A between the three H-bond-focus residues
    # as a quick "is this geometry still intact" sanity check.
    from apo_utils import FOCUS_HBOND_RESIDS
    print("\nH-bond-focus residue pairwise distances:")
    for i, ri in enumerate(resids):
        if ri not in FOCUS_HBOND_RESIDS:
            continue
        for j, rj in enumerate(resids):
            if rj not in FOCUS_HBOND_RESIDS or rj <= ri:
                continue
            d = mat[i, j]
            flag = "  <-- within typical H-bond range" if d <= 4.0 else ""
            print(f"  {labels[i]} - {labels[j]}: {d:.2f} A{flag}")

    return mat, resids, labels


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdb", required=True, help="Single-frame PDB to analyze")
    p.add_argument("--out", required=True, help="Output CSV path for the distance matrix")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.pdb, args.out)
