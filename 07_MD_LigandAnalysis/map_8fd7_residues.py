"""
Map the curated focus-residue numbering (defined against the WT_BEN /
Q1060M_BEN homology-model numbering, segid PROB) onto the 8FD7 cryo-EM
structure's own numbering (segid PROD), via a pairwise sequence alignment.

Why this is needed: 8FD7 is a cryo-EM structure with a DIFFERENT residue
numbering scheme than the modeled WT/Q1060M systems (confirmed directly —
e.g. WT resid 1132 is SER, 8FD7 resid 1132 is LYS; they are not the same
position), plus 8FD7 has unresolved loops (gaps) that WT's homology model
doesn't have. A straight resid-to-resid lookup is wrong; we align the two
sequences and carry over the mapping at aligned (non-gap) columns only.

Usage:
    python map_8fd7_residues.py --wt-psf .../WT-0/step5_input.psf \\
        --other-psf .../8FD7-0/step5_input.psf \\
        --wt-segid PROB --other-segid PROD
"""

import argparse
import MDAnalysis as mda

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "CYX": "C", "CYM": "C",
}

from md_utils import FOCUS_HBOND_RESIDS, FOCUS_HYDROPHOBIC_RESIDS


def get_sequence(psf, segid):
    """Return (resids, one_letter_seq) for a segid's CA atoms, sorted by resid."""
    u = mda.Universe(psf)
    ca = u.select_atoms(f"protein and segid {segid} and name CA")
    pairs = sorted(zip(ca.resids, ca.resnames), key=lambda x: x[0])
    resids = [r for r, _ in pairs]
    seq = "".join(AA3TO1.get(n, "X") for _, n in pairs)
    return resids, seq


def needleman_wunsch(seq_a, seq_b, match=2, mismatch=-1, gap=-2):
    """
    Minimal global alignment (linear gap penalty). Fine here because the
    two sequences are expected to be >90% identical (same channel, just
    different numbering/construct) — no need for an affine-gap library.
    Returns (aligned_a, aligned_b) with '-' for gaps.
    """
    n, m = len(seq_a), len(seq_b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * gap
    for j in range(1, m + 1):
        score[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if seq_a[i - 1] == seq_b[j - 1] else mismatch
            score[i][j] = max(
                score[i - 1][j - 1] + s,
                score[i - 1][j] + gap,
                score[i][j - 1] + gap,
            )

    aligned_a, aligned_b = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            s = match if seq_a[i - 1] == seq_b[j - 1] else mismatch
            if score[i][j] == score[i - 1][j - 1] + s:
                aligned_a.append(seq_a[i - 1]); aligned_b.append(seq_b[j - 1])
                i -= 1; j -= 1
                continue
        if i > 0 and score[i][j] == score[i - 1][j] + gap:
            aligned_a.append(seq_a[i - 1]); aligned_b.append("-")
            i -= 1
            continue
        aligned_a.append("-"); aligned_b.append(seq_b[j - 1])
        j -= 1
    return "".join(reversed(aligned_a)), "".join(reversed(aligned_b))


def build_resid_map(resids_a, seq_a, resids_b, seq_b, aligned_a, aligned_b):
    """Walk the alignment columns, map resid_a -> resid_b at matched (non-gap) columns."""
    mapping = {}
    ia = ib = 0
    for ca, cb in zip(aligned_a, aligned_b):
        ra = resids_a[ia] if ca != "-" else None
        rb = resids_b[ib] if cb != "-" else None
        if ca != "-" and cb != "-":
            mapping[ra] = (rb, ca == cb)
        if ca != "-":
            ia += 1
        if cb != "-":
            ib += 1
    return mapping


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wt-psf", required=True)
    p.add_argument("--other-psf", required=True)
    p.add_argument("--wt-segid", default="PROB")
    p.add_argument("--other-segid", default="PROD")
    p.add_argument("--resids", type=int, nargs="*", default=None,
                    help="WT resids to map (default: the FOCUS_* lists from md_utils.py)")
    args = p.parse_args()

    resids_wt, seq_wt = get_sequence(args.wt_psf, args.wt_segid)
    resids_ot, seq_ot = get_sequence(args.other_psf, args.other_segid)
    print(f"WT {args.wt_segid}: {len(seq_wt)} residues ({resids_wt[0]}-{resids_wt[-1]})")
    print(f"Other {args.other_segid}: {len(seq_ot)} residues ({resids_ot[0]}-{resids_ot[-1]})")

    aln_wt, aln_ot = needleman_wunsch(seq_wt, seq_ot)
    n_ident = sum(1 for a, b in zip(aln_wt, aln_ot) if a == b and a != "-")
    n_aligned = sum(1 for a, b in zip(aln_wt, aln_ot) if a != "-" and b != "-")
    print(f"Alignment: {n_aligned} aligned columns, {n_ident} identical "
          f"({100*n_ident/max(n_aligned,1):.1f}% identity over aligned region)")

    mapping = build_resid_map(resids_wt, seq_wt, resids_ot, seq_ot, aln_wt, aln_ot)

    focus = args.resids if args.resids else sorted(set(FOCUS_HBOND_RESIDS) | set(FOCUS_HYDROPHOBIC_RESIDS))
    print(f"\n{'WT resid':>10} {'WT aa':>6} {'-> other resid':>15} {'other aa':>10}  match?")
    new_hbond, new_hydro = [], []
    for r in focus:
        if r not in mapping:
            print(f"{r:>10} {'?':>6} {'NOT ALIGNED (gap)':>15}")
            continue
        other_r, is_match = mapping[r]
        wt_aa = seq_wt[resids_wt.index(r)]
        other_aa = seq_ot[resids_ot.index(other_r)]
        flag = "" if is_match else "  <-- MISMATCH, check manually"
        print(f"{r:>10} {wt_aa:>6} {other_r:>15} {other_aa:>10}{flag}")
        if r in FOCUS_HBOND_RESIDS:
            new_hbond.append(int(other_r))
        if r in FOCUS_HYDROPHOBIC_RESIDS:
            new_hydro.append(int(other_r))

    print(f"\nFOCUS_HBOND_RESIDS (8FD7)       = {sorted(new_hbond)}")
    print(f"FOCUS_HYDROPHOBIC_RESIDS (8FD7) = {sorted(new_hydro)}")


if __name__ == "__main__":
    main()
