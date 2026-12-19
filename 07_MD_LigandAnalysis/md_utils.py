"""
Shared constants, helpers, and analysis functions used by all plot scripts.
"""

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import distances

# ---------------------------------------------------------------------------
# Domain / color constants
# ---------------------------------------------------------------------------

VSD_DOMAINS = {
    "VSD1": (252,  446),
    "VSD2": (635,  792),
    "VSD3": (1033, 1197),
    "VSD4": (1393, 1532),
}

VSD_COLORS = {
    "VSD1":        "#0072B2",
    "VSD2":        "#E69F00",
    "VSD3":        "#009E73",
    "VSD4":        "#CC79A7",
    "Pore/Linker": "#999999",
}

ELEMENT_COLORS = {
    "C": "#404040", "N": "#4169E1", "O": "#FF4444",
    "H": "#BBBBBB", "S": "#DAA520", "F": "#90EE90",
    "CL": "#32CD32", "P": "#FF8C00",
}

# CHARMM ring atom names per aromatic residue
AROMATIC_RING_ATOMS = {
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"],   # 6-membered ring
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
    "HSD": ["CG", "ND1", "CD2", "CE1", "NE2"],
    "HSE": ["CG", "ND1", "CD2", "CE1", "NE2"],
    "HSP": ["CG", "ND1", "CD2", "CE1", "NE2"],
}

_HYDROPHOBIC_RESNAMES = "ALA VAL LEU ILE MET PHE TRP PRO CYS"

# ---------------------------------------------------------------------------
# Curated focus-residue lists (IV_SI special issue — Benidipine-bound MD)
# Hydrogen bonds and hydrophobic contacts are reported ONLY for these
# residues, regardless of what the distance-cutoff pass (contact_resids)
# also happens to pick up. Edit here to change the focus set for all plots.
#
# Grounded against Wei et al. 2024, Nat Commun 15:2772
# (https://doi.org/10.1038/s41467-024-47116-8), "Antagonism of benidipine"
# section — CaV1.2BEN structure, DIII-DIV fenestration site:
#   "...forms hydrogen bond with S1132 (P1III)... hydrogen bonds with
#    T1056 (S5III) and Q1060 (S5III)..."
#   "...hydrophobic pocket formed by residues I1046, I1049, V1053 (S5III),
#    F1181 (S6III), M1509, F1513 (S6IV)..."
#   plus F1129 (DIIIP1) and M1178 (S6III), named in the same section's
#   CaV1.2-vs-CaV3.1 comparison as residues lining this same pocket.
# NOTE: an earlier version of this list wrongly included Y1508 and A1512 —
# those are TETRANDRINE's binding residues (central pore cavity, a
# different ligand/site in the same paper, see "Recognition of
# tetrandrine"), not benidipine's. I1173 never appears in the paper at all.
# ---------------------------------------------------------------------------
FOCUS_HBOND_RESIDS = [1056, 1060, 1132]              # T1056, (Q/M)1060, S1132
FOCUS_HYDROPHOBIC_RESIDS = [1046, 1049, 1053, 1129, 1178, 1181, 1509, 1513]
# I1046, I1049, V1053, F1129, M1178, F1181, M1509, F1513

# Aromatic residues among the hydrophobic focus set — used to restrict
# pi-stacking detection to the same curated residues instead of whatever
# the cutoff pass happens to find.
FOCUS_AROMATIC_RESIDS = [1129, 1181, 1513]           # F1129, F1181, F1513

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def assign_domain(resid):
    for name, (lo, hi) in VSD_DOMAINS.items():
        if lo <= resid <= hi:
            return name
    return "Pore/Linker"


def _guess_element(atom):
    """Infer element from atom name when PSF has no element field."""
    try:
        el = atom.element
        if el:
            return el
    except Exception:
        pass
    name = atom.name.strip()
    # Strip leading digits (e.g. "1HB" → "H")
    name = name.lstrip("0123456789")
    # Take first character, map common CHARMM types
    return name[0].upper() if name else "X"


def elem_color(element):
    return ELEMENT_COLORS.get(str(element).upper().strip(), "#FF69B4")


def ring_normal(positions):
    """Unit normal to the best-fit plane of ring atom positions (SVD)."""
    centered = positions - positions.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    return Vt[-1]


def find_ligand_aromatic_rings(ligand):
    """Return list of AtomGroups, each being one aromatic ring in the ligand."""
    try:
        aromatic = ligand.select_atoms("type CA")
        if len(aromatic) == 0:
            # Fallback: C atoms with exactly 3 heavy-atom bonds
            candidates = []
            for atom in ligand.select_atoms("name C*"):
                heavy_bonds = [b for b in atom.bonds
                               for ba in b.atoms
                               if ba.index != atom.index and not ba.name.startswith("H")]
                if len(heavy_bonds) == 3:
                    candidates.append(atom.index)
            if not candidates:
                return []
            aromatic = ligand.universe.atoms[candidates]
    except Exception:
        return []

    aromatic_set = set(aromatic.indices)
    adj = {idx: [] for idx in aromatic_set}
    for atom in aromatic:
        for bond in atom.bonds:
            for other in bond.atoms:
                if other.index != atom.index and other.index in aromatic_set:
                    adj[atom.index].append(other.index)

    visited, rings = set(), []
    for start in sorted(aromatic_set):
        if start in visited:
            continue
        component, stack = [], [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            stack.extend(adj[node])
        if len(component) >= 4:
            rings.append(ligand.universe.atoms[component])
    return rings


def resid_label(resid, protein):
    """Return 'RESNAME{resid}' string for axis labeling."""
    sel = protein.select_atoms(f"resid {resid} and name CA")
    resname = sel.residues[0].resname if len(sel.residues) > 0 else "UNK"
    return f"{resname}{resid}"

# ---------------------------------------------------------------------------
# Basic analysis (unchanged from original)
# ---------------------------------------------------------------------------

def restore_native_numbering(u, native_psf):
    """Transplant resid/resname/bonds from the system's own step5_input.psf onto a
    Universe built from a cpptraj-written companion PDB (for the AMBER-native
    --topology/--nc path): cpptraj renumbers residues sequentially from 1 and drops
    connectivity when writing a plain PDB from a Chamber-style parm7, discarding both
    the native/literature numbering FOCUS_HBOND_RESIDS/FOCUS_HYDROPHOBIC_RESIDS are
    defined against, and the bonds _manual_hbonds needs (atom.bonds, to find the H
    attached to a donor heavy atom) — numbering confirmed missing in the
    psf-vs-companion-PDB pilot cross-check, 2026-12-07; the bonds gap only surfaced
    running the full BEN plotting pipeline end-to-end the next day (NoDataError: This
    Universe does not contain bonds information), since the earlier pilot only
    exercised topology loading, not analyze_interactions.

    segid isn't transplanted: the companion PDB collapses it to one placeholder
    ('SYSTEM'), and restoring it would mean rebuilding Universe segments rather than
    relabeling (MDAnalysis raises NotImplementedError on a plain residues.segids
    assignment across segments) — but segid is only ever read once in this codebase
    (select_ligand's `segid {segname}` try), which already falls through to its
    `resname {segname}` fallback on the existing psf+dcd pipeline too, since the real
    psf segid for the ligand is 'HETA', not the ligand's own resname. Not load-bearing.

    Safe because atom order is identical between the two files (same parm7 origin);
    this only overwrites topology labels/connectivity, never coordinates. Verified in
    that same pilot: 0/400035 atom name mismatches, 0/98459 residue atom-count
    mismatches. Transplanting the PSF's exact bond list (atom-index pairs, valid
    1:1 since atom order matches) is used instead of MDAnalysis's distance-based
    guess_bonds() — guessing is unreliable around Ca2+ and other ions that don't
    follow normal covalent-bond-length heuristics."""
    psf_u = mda.Universe(native_psf)
    if len(psf_u.atoms) != len(u.atoms):
        raise ValueError(
            f"Atom count mismatch between {native_psf} ({len(psf_u.atoms)}) and the "
            f"loaded topology ({len(u.atoms)}) — can't safely transplant numbering.")
    if (psf_u.atoms.names != u.atoms.names).any():
        raise ValueError(
            f"Atom name/order mismatch against {native_psf} — can't safely transplant "
            f"numbering (this topology may not come from the same system).")
    u.residues.resids = psf_u.residues.resids
    u.residues.resnames = psf_u.residues.resnames
    u.add_bonds(psf_u.bonds.indices)
    return u


def load_universe(topology, trajectory, native_psf=None):
    """topology/trajectory: CHARMM psf+dcd or AMBER plain-PDB companion+nc (MDAnalysis
    picks the reader from the file extension either way; nc segments concatenate like
    dcd). For the AMBER-native path, pass native_psf (the system's own step5_input.psf)
    to restore literature resid/resname — see restore_native_numbering."""
    u = mda.Universe(topology, trajectory)
    if native_psf is not None:
        restore_native_numbering(u, native_psf)
    print(f"  {len(u.trajectory)} frames | {len(u.atoms)} atoms")
    return u


def select_ligand(u, segname):
    lig = u.select_atoms(f"segid {segname}")
    if len(lig) == 0:
        lig = u.select_atoms(f"resname {segname}")
    if len(lig) == 0:
        raise ValueError(f"No atoms found with segid or resname '{segname}'.")
    return lig


def detect_contact_residues(u, ligand, protein, cutoff, stride):
    contact_resids = set()
    for _ in u.trajectory[::stride]:
        dists = distances.distance_array(
            ligand.positions, protein.positions, box=u.dimensions
        )
        close = dists.min(axis=0) < cutoff
        for atom in protein.atoms[close]:
            contact_resids.add(atom.resid)
    return sorted(contact_resids)


def run_analysis(u, ligand, protein, contact_resids, stride):
    contact_atoms = protein.select_atoms(
        "resid " + " ".join(str(r) for r in contact_resids)
    )
    resid_slices = {r: (contact_atoms.resids == r) for r in contact_resids}
    n_frames = len(u.trajectory[::stride])
    com_xy = np.zeros((n_frames, 2))
    dist_matrix = np.zeros((n_frames, len(contact_resids)))

    for fi, _ in enumerate(u.trajectory[::stride]):
        com_xy[fi] = ligand.center_of_mass()[:2]
        dists = distances.distance_array(
            ligand.positions, contact_atoms.positions, box=u.dimensions
        ).min(axis=0)
        for ri, resid in enumerate(contact_resids):
            dist_matrix[fi, ri] = dists[resid_slices[resid]].min()

    # MDAnalysis reports .time in ps (its internal convention); converted to ns
    # once here since every plot_*.py module only ever stores/plots this array
    # (no arithmetic depends on the unit), so a single conversion point keeps
    # apo and BEN plots on consistent ns axes without touching each plot file.
    times = np.array([u.trajectory[::stride][fi].time for fi in range(n_frames)]) / 1000.0
    return com_xy, dist_matrix, times


def get_protein_ca_mean(u, protein, stride):
    ca = protein.select_atoms("name CA")
    xyz_sum = np.zeros((len(ca), 3))
    count = 0
    for _ in u.trajectory[::stride]:
        xyz_sum += ca.positions
        count += 1
    ca_mean = xyz_sum / count
    return ca, ca_mean   # ca_mean shape (n_ca, 3); [:, :2] gives XY

# ---------------------------------------------------------------------------
# Interaction analysis
# ---------------------------------------------------------------------------

def _manual_hbonds(u, ligand, protein, contact_resids, stride,
                   da_min, da_max, angle_min):
    """
    Fast manual H-bond detection restricted to contact residues.
    Avoids MDAnalysis HBA which scans all protein atoms (~100x slower).

    Donors:   N or O atoms bonded to at least one H
    Acceptors: N or O atoms
    Criterion: D-A distance in [da_min, da_max] AND D-H-A angle >= angle_min
    """
    cr_sel   = "resid " + " ".join(str(r) for r in contact_resids)
    cr_idx   = {r: i for i, r in enumerate(contact_resids)}
    n_frames = len(u.trajectory[::stride])
    n_cr     = len(contact_resids)
    hb_matrix = np.zeros((n_frames, n_cr), dtype=bool)

    # Pre-select atom groups (static — positions update each frame)
    # Protein donors in contact residues: N/O with bonded H
    prot_no   = protein.select_atoms(f"(name N* or name O*) and {cr_sel}")
    prot_don  = []   # list of (donor_atom, [H_atom, ...])
    for atom in prot_no:
        hs = [b for bond in atom.bonds for b in bond.atoms
              if b.index != atom.index and b.name.startswith("H")]
        if hs:
            prot_don.append((atom, hs))

    # Protein acceptors in contact residues: N or O (no H required)
    prot_acc  = prot_no   # same selection; acceptors don't need H

    # Ligand donors: N/O with bonded H
    lig_no    = ligand.select_atoms("name N* or name O*")
    lig_don   = []
    for atom in lig_no:
        hs = [b for bond in atom.bonds for b in bond.atoms
              if b.index != atom.index and b.name.startswith("H")]
        if hs:
            lig_don.append((atom, hs))

    lig_acc   = lig_no    # ligand acceptors

    cos_min   = np.cos(np.radians(180 - angle_min))  # cos of supplement

    def _check_hb(donors, acceptors, box):
        """Return set of acceptor atom indices involved in H-bonds."""
        hits = set()
        if not donors or not len(acceptors):
            return hits
        acc_pos = acceptors.positions
        for donor, h_list in donors:
            d_pos = donor.position
            dists = np.linalg.norm(acc_pos - d_pos, axis=1)
            cands = np.where((dists >= da_min) & (dists <= da_max))[0]
            for ci in cands:
                acc_pos_c = acc_pos[ci]
                # Check angle for each H on the donor
                for h in h_list:
                    h_pos  = h.position
                    v_dh   = h_pos  - d_pos
                    v_ha   = acc_pos_c - h_pos
                    norm1  = np.linalg.norm(v_dh)
                    norm2  = np.linalg.norm(v_ha)
                    if norm1 < 1e-6 or norm2 < 1e-6:
                        continue
                    cos_a  = np.dot(v_dh, v_ha) / (norm1 * norm2)
                    # D-H-A angle: arccos of dot(H->D, H->A) — use supplement
                    v_hd   = d_pos - h_pos
                    cos_dha = np.dot(v_hd, v_ha) / (np.linalg.norm(v_hd) * norm2 + 1e-9)
                    angle_dha = np.degrees(np.arccos(np.clip(cos_dha, -1, 1)))
                    if angle_dha >= angle_min:
                        hits.add(acceptors.atoms[ci].resid)
                        break
        return hits

    for fi, _ in enumerate(u.trajectory[::stride]):
        box = u.dimensions
        # Protein donor → ligand acceptor (mark protein residue as donor)
        for donor, h_list in prot_don:
            d_pos  = donor.position
            acc_pos = lig_acc.positions
            dists  = np.linalg.norm(acc_pos - d_pos, axis=1)
            cands  = np.where((dists >= da_min) & (dists <= da_max))[0]
            for ci in cands:
                for h in h_list:
                    v_hd  = d_pos - h.position
                    v_ha  = acc_pos[ci] - h.position
                    n1, n2 = np.linalg.norm(v_hd), np.linalg.norm(v_ha)
                    if n1 < 1e-6 or n2 < 1e-6:
                        continue
                    ang = np.degrees(np.arccos(np.clip(np.dot(v_hd, v_ha)/(n1*n2), -1, 1)))
                    if ang >= angle_min:
                        ri = cr_idx.get(donor.resid)
                        if ri is not None:
                            hb_matrix[fi, ri] = True
                        break

        # Ligand donor → protein acceptor (mark protein residue as acceptor)
        if lig_don and len(prot_acc):
            acc_pos = prot_acc.positions
            for donor, h_list in lig_don:
                d_pos = donor.position
                dists = np.linalg.norm(acc_pos - d_pos, axis=1)
                cands = np.where((dists >= da_min) & (dists <= da_max))[0]
                for ci in cands:
                    for h in h_list:
                        v_hd = d_pos - h.position
                        v_ha = acc_pos[ci] - h.position
                        n1, n2 = np.linalg.norm(v_hd), np.linalg.norm(v_ha)
                        if n1 < 1e-6 or n2 < 1e-6:
                            continue
                        ang = np.degrees(np.arccos(np.clip(np.dot(v_hd, v_ha)/(n1*n2), -1, 1)))
                        if ang >= angle_min:
                            resid = prot_acc.atoms[ci].resid
                            ri    = cr_idx.get(resid)
                            if ri is not None:
                                hb_matrix[fi, ri] = True
                            break

    return hb_matrix


def analyze_interactions(u, ligand, protein, contact_resids, times, stride,
                         hbond_da_min=3.0, hbond_da_max=3.5, hbond_angle_min=120,
                         hydro_min=3.9, hydro_max=4.5,
                         sb_min=3.2, sb_max=4.0,
                         pi_min=4.5, pi_max=6.0,
                         hbond_resids=None, hydrophobic_resids=None):
    """
    Run all interaction analyses in a single trajectory pass.
    H-bonds use a fast manual implementation restricted to contact residues
    (replaces MDAnalysis HBA which was ~100x slower on large systems).

    H-bonds and hydrophobic contacts are restricted to curated residue lists
    (FOCUS_HBOND_RESIDS / FOCUS_HYDROPHOBIC_RESIDS by default) rather than
    the dynamic cutoff-detected `contact_resids` — these are the residues
    the special-issue figures should report on. Salt bridges and pi-stacking
    still scan `contact_resids` (pi-stacking further narrowed to the
    aromatic members of the hydrophobic focus set).

    Returns dict with keys: hbonds, hydrophobic, saltbridges, pistacking.
    Each value carries its own "resids" list describing its matrix columns
    (they are no longer assumed to share indexing with `contact_resids`).
    """
    if hbond_resids is None:
        hbond_resids = FOCUS_HBOND_RESIDS
    if hydrophobic_resids is None:
        hydrophobic_resids = FOCUS_HYDROPHOBIC_RESIDS

    n_frames = len(times)
    n_cr     = len(contact_resids)
    cr_idx   = {r: i for i, r in enumerate(contact_resids)}

    print(f"  Computing H-bonds (manual, focus residues only: {hbond_resids})...")
    hb_matrix = _manual_hbonds(u, ligand, protein, hbond_resids, stride,
                                hbond_da_min, hbond_da_max, hbond_angle_min)

    # ---- Pre-select protein atoms restricted to the hydrophobic focus set ----
    hp_sel = "resid " + " ".join(str(r) for r in hydrophobic_resids)

    prot_hydro = protein.select_atoms(
        f"({' or '.join('resname ' + r for r in _HYDROPHOBIC_RESNAMES.split())}) and name C* and {hp_sel}"
    )
    lig_hydro = ligand.select_atoms("name C*")

    # ---- Pre-select protein atoms restricted to contact residues (salt bridges) ----
    cr_sel = "resid " + " ".join(str(r) for r in contact_resids)

    prot_pos_sb = protein.select_atoms(
        f"((resname LYS and name NZ) or (resname ARG and name NH1 NH2 NE) or "
        f"(resname HSP and name ND1 NE2)) and {cr_sel}"
    )
    prot_neg_sb = protein.select_atoms(
        f"((resname ASP and name OD1 OD2) or (resname GLU and name OE1 OE2)) and {cr_sel}"
    )
    try:
        lig_charges = ligand.atoms.charges
        lig_pos = ligand.atoms[lig_charges > 0.3]
        lig_neg = ligand.atoms[lig_charges < -0.3]
    except Exception:
        lig_pos = ligand.atoms[[]]
        lig_neg = ligand.atoms[[]]

    # Pi-stacking: aromatic residues within the hydrophobic focus set only
    # (not the dynamic cutoff-detected contact_resids)
    hp_idx = {r: i for i, r in enumerate(hydrophobic_resids)}
    pi_resids, pi_ring_sel = [], {}
    for resid in hydrophobic_resids:
        res_atoms = protein.select_atoms(f"resid {resid}")
        if not len(res_atoms):
            continue
        resname = res_atoms.residues[0].resname
        ring_names = AROMATIC_RING_ATOMS.get(resname)
        if ring_names:
            ring = res_atoms.select_atoms("name " + " ".join(ring_names))
            if len(ring) >= 3:
                pi_resids.append(resid)
                pi_ring_sel[resid] = ring

    lig_rings = find_ligand_aromatic_rings(ligand)
    n_pi = len(pi_resids)
    n_hp = len(hydrophobic_resids)

    hydro_matrix = np.zeros((n_frames, n_hp), dtype=bool)
    sb_matrix    = np.zeros((n_frames, n_cr), dtype=bool)
    pi_matrix    = np.zeros((n_frames, n_pi), dtype=bool)
    pi_dists     = np.full((n_frames, n_pi), np.nan)
    pi_angles    = np.full((n_frames, n_pi), np.nan)
    pi_types     = np.full((n_frames, n_pi), "", dtype=object)

    for fi, _ in enumerate(u.trajectory[::stride]):
        # Hydrophobic
        if len(prot_hydro) and len(lig_hydro):
            d = distances.distance_array(lig_hydro.positions, prot_hydro.positions, box=u.dimensions)
            close = ((d >= hydro_min) & (d <= hydro_max)).any(axis=0)
            for atom in prot_hydro[close]:
                if atom.resid in hp_idx:
                    hydro_matrix[fi, hp_idx[atom.resid]] = True

        # Salt bridges: pos ligand ↔ neg protein
        if len(lig_pos) and len(prot_neg_sb):
            d = distances.distance_array(lig_pos.positions, prot_neg_sb.positions, box=u.dimensions)
            close = ((d >= sb_min) & (d <= sb_max)).any(axis=0)
            for atom in prot_neg_sb[close]:
                if atom.resid in cr_idx:
                    sb_matrix[fi, cr_idx[atom.resid]] = True

        # Salt bridges: neg ligand ↔ pos protein
        if len(lig_neg) and len(prot_pos_sb):
            d = distances.distance_array(lig_neg.positions, prot_pos_sb.positions, box=u.dimensions)
            close = ((d >= sb_min) & (d <= sb_max)).any(axis=0)
            for atom in prot_pos_sb[close]:
                if atom.resid in cr_idx:
                    sb_matrix[fi, cr_idx[atom.resid]] = True

        # Pi-stacking
        if lig_rings and n_pi:
            lig_centers  = [r.positions.mean(axis=0) for r in lig_rings]
            lig_normals  = [ring_normal(r.positions) for r in lig_rings]
            for pi_i, resid in enumerate(pi_resids):
                ring_pos = pi_ring_sel[resid].positions
                p_center = ring_pos.mean(axis=0)
                p_normal = ring_normal(ring_pos)
                best_dist = np.inf
                best_angle = np.nan
                for lc, ln in zip(lig_centers, lig_normals):
                    dist = np.linalg.norm(p_center - lc)
                    if pi_min <= dist <= pi_max and dist < best_dist:
                        best_dist = dist
                        cos = np.clip(abs(np.dot(p_normal, ln)), 0, 1)
                        best_angle = np.degrees(np.arccos(cos))
                if not np.isinf(best_dist):
                    pi_dists[fi, pi_i] = best_dist
                    pi_angles[fi, pi_i] = best_angle
                    pi_types[fi, pi_i] = (
                        "face-to-face" if best_angle < 30 else
                        "T-shaped" if best_angle > 60 else "intermediate"
                    )
                    pi_matrix[fi, pi_i] = True

    return {
        "hbonds":      {"matrix": hb_matrix,    "resids": hbond_resids},
        "hydrophobic": {"matrix": hydro_matrix, "resids": hydrophobic_resids},
        "saltbridges": {"matrix": sb_matrix,    "resids": contact_resids},
        "pistacking":  {
            "matrix":   pi_matrix,
            "distances": pi_dists,
            "angles":    pi_angles,
            "types":     pi_types,
            "resids":    pi_resids,
        },
    }


def run_extended_analysis(u, ligand, protein, contact_resids, times, stride,
                           atom_contact_cutoff=5.0):
    """
    Single trajectory pass computing:
    - Ligand RMSD (vs frame 0, heavy atoms, no superposition)
    - Ligand COM Z
    - Per-atom RMSF of ligand heavy atoms
    - Per-CA RMSF of pocket residues
    - Atom-residue contact events (distance < atom_contact_cutoff)
    """
    lig_heavy  = ligand.select_atoms("not name H*")
    pocket_ca  = protein.select_atoms(
        "name CA and resid " + " ".join(str(r) for r in contact_resids)
    )
    cr_atoms   = protein.select_atoms("resid " + " ".join(str(r) for r in contact_resids))
    cr_idx     = {r: i for i, r in enumerate(contact_resids)}

    n_frames   = len(times)
    n_lig      = len(lig_heavy)
    n_pca      = len(pocket_ca)

    rmsd       = np.zeros(n_frames)
    com_z      = np.zeros(n_frames)
    lig_xyz    = np.zeros((n_frames, n_lig, 3))
    pca_xyz    = np.zeros((n_frames, n_pca, 3))
    evt_times, evt_lig, evt_res = [], [], []   # contact event sparse storage

    # Reference = frame 0
    u.trajectory[0]
    ref_pos = lig_heavy.positions.copy()

    for fi, _ in enumerate(u.trajectory[::stride]):
        curr = lig_heavy.positions.copy()
        rmsd[fi]      = np.sqrt(((curr - ref_pos) ** 2).sum(axis=1).mean())
        com_z[fi]     = ligand.center_of_mass()[2]
        lig_xyz[fi]   = curr
        pca_xyz[fi]   = pocket_ca.positions

        # Atom-residue contacts
        d = distances.distance_array(curr, cr_atoms.positions, box=u.dimensions)
        lig_ai, cr_ai = np.where(d < atom_contact_cutoff)
        for lai, cai in zip(lig_ai, cr_ai):
            resid = cr_atoms.atoms[cai].resid
            ri    = cr_idx.get(resid)
            if ri is not None:
                evt_times.append(times[fi])
                evt_lig.append(lai)
                evt_res.append(ri)

    lig_mean  = lig_xyz.mean(axis=0)
    rmsf_lig  = np.sqrt(((lig_xyz - lig_mean) ** 2).sum(axis=2).mean(axis=0))
    pca_mean  = pca_xyz.mean(axis=0)
    rmsf_pca  = np.sqrt(((pca_xyz - pca_mean) ** 2).sum(axis=2).mean(axis=0))

    return {
        "rmsd": rmsd,
        "com_z": com_z,
        "rmsf_ligand": {
            "values":   rmsf_lig,
            "names":    np.array([a.name    for a in lig_heavy]),
            "elements": np.array([_guess_element(a) for a in lig_heavy]),
        },
        "rmsf_pocket": {
            "values":   rmsf_pca,
            "resids":   pocket_ca.resids,
            "resnames": np.array([r.resname for r in pocket_ca.residues]),
        },
        "atom_residue": {
            "times":          np.array(evt_times, dtype=float),
            "lig_atom_idxs":  np.array(evt_lig,   dtype=int),
            "resid_idxs":     np.array(evt_res,    dtype=int),
            "lig_atom_names": np.array([a.name for a in lig_heavy]),
            "contact_resids": list(contact_resids),
        },
    }

# ---------------------------------------------------------------------------
# Master convenience wrapper
# ---------------------------------------------------------------------------

def run_full_analysis(topology, trajectory, segname, cutoff, stride, native_psf=None):
    print("Loading topology and trajectory...")
    u = load_universe(topology, trajectory, native_psf=native_psf)

    ligand  = select_ligand(u, segname)
    protein = u.select_atoms("protein")
    if not len(protein):
        raise ValueError("No protein atoms found.")
    print(f"  Ligand: {len(ligand)} atoms | Protein: {protein.n_residues} residues")

    print(f"Pass 1: contact residues within {cutoff} Å...")
    contact_resids = detect_contact_residues(u, ligand, protein, cutoff, stride)
    print(f"  Found {len(contact_resids)} contact residues.")
    if not contact_resids:
        raise RuntimeError(f"No residues within {cutoff} Å. Try increasing --cutoff.")

    print("Pass 2: distances and ligand COM...")
    com_xy, dist_matrix, times = run_analysis(u, ligand, protein, contact_resids, stride)

    print("Pass 3: protein Cα mean positions...")
    ca, ca_mean = get_protein_ca_mean(u, protein, stride)

    return dict(
        u=u, ligand=ligand, protein=protein,
        com_xy=com_xy, dist_matrix=dist_matrix, times=times,
        contact_resids=contact_resids,
        ca=ca, ca_mean=ca_mean,   # ca_mean shape (n_ca, 3)
    )
