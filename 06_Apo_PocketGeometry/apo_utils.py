"""
Shared constants and helpers for apo (no-ligand) pocket-geometry comparisons —
relaxed vs nonrelaxed starting models, compared frame-by-frame rather than
over a full DCD/NC trajectory.

Keep FOCUS_HBOND_RESIDS / FOCUS_HYDROPHOBIC_RESIDS in sync with
../../4.5_Analysis/MD-LigandAnalysis/md_utils.py if the curated residue set
for the special issue changes.

Grounded against Wei et al. 2024, Nat Commun 15:2772
(https://doi.org/10.1038/s41467-024-47116-8), "Antagonism of benidipine"
section — see md_utils.py for the full citation/derivation. Y1508 and A1512
were removed from an earlier version of this list: they are TETRANDRINE's
binding residues (a different ligand/site in the same paper), not
benidipine's.
"""

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import distances

FOCUS_HBOND_RESIDS = [1056, 1060, 1132]                              # T1056, (Q/M)1060, S1132
FOCUS_HYDROPHOBIC_RESIDS = [1046, 1049, 1053, 1129, 1178, 1181, 1509, 1513]
FOCUS_RESIDS = sorted(set(FOCUS_HBOND_RESIDS) | set(FOCUS_HYDROPHOBIC_RESIDS))

# tleap/CHARMM-GUI topology building renumbers protein residues sequentially from 1,
# discarding native/author resSeq whenever the modeled cryo-EM structure has
# missing/unresolved residues. The size of that gap differs between the Relaxed and
# Nonrelaxed starting models, so native_resid - offset = resid in the extracted
# pub_frames PDBs, with a different offset per set. Fit directly against the actual
# extracted <system>_rep<k>_<tag>.pdb files (not the pre-topology step5_input.pdb,
# which is off by 2 residues from the final cpptraj-stripped output) across multiple
# reps/tags/systems in both sets, confirmed by exact FOCUS_RESIDS identity matches
# and by the E1135K mutation (GLU->LYS) landing correctly in both sets.
NATIVE_TO_AMBER_OFFSET = {"nonrelaxed": 194, "relaxed": 189}

# The 5 frames requested per model: 1 minimization + 1 equilibration +
# 3 production (beginning / middle / end).
STAGES = ["minimization", "equilibration", "production_begin", "production_middle", "production_end"]


def _amber_resid(resid, variant):
    """Translate a native/literature resid to the AMBER-topology resid for selection.

    variant is 'relaxed', 'nonrelaxed', or None (no translation — resid is already
    in the universe's own numbering, e.g. for a non-CHARMM-GUI/AMBER PDB).
    """
    if variant is None:
        return resid
    return resid - NATIVE_TO_AMBER_OFFSET[variant]


def resid_label(resid, universe, variant=None):
    """Return 'RESNAME{resid}' for axis/column labeling (resid kept in native numbering)."""
    sel = universe.select_atoms(f"resid {_amber_resid(resid, variant)} and name CA")
    resname = sel.residues[0].resname if len(sel.residues) > 0 else "UNK"
    return f"{resname}{resid}"


def pairwise_min_distance(universe, resid_a, resid_b, variant=None):
    """Minimum heavy-atom distance between two residues (side chain + backbone)."""
    a = universe.select_atoms(f"resid {_amber_resid(resid_a, variant)} and not name H*")
    b = universe.select_atoms(f"resid {_amber_resid(resid_b, variant)} and not name H*")
    if len(a) == 0 or len(b) == 0:
        return np.nan
    box = universe.dimensions if universe.dimensions is not None else None
    d = distances.distance_array(a.positions, b.positions, box=box)
    return float(d.min())


def pocket_distance_matrix(universe, resids=None, variant=None):
    """Symmetric residue x residue minimum heavy-atom distance matrix for the focus set."""
    if resids is None:
        resids = FOCUS_RESIDS
    n = len(resids)
    mat = np.full((n, n), np.nan)
    for i, ri in enumerate(resids):
        for j, rj in enumerate(resids):
            if j < i:
                mat[i, j] = mat[j, i]
            elif j == i:
                mat[i, j] = 0.0
            else:
                mat[i, j] = pairwise_min_distance(universe, ri, rj, variant=variant)
    return mat, resids


def load_single_frame(topology, coordinates=None):
    """
    Load a single-structure Universe. Works for:
      - a PDB on its own (coordinates=None)
      - a parm7/psf topology + a single-frame restart (rst7) or trajectory frame
    """
    if coordinates is None:
        return mda.Universe(topology)
    return mda.Universe(topology, coordinates)
