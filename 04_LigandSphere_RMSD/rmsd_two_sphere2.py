#!/usr/bin/env python3
"""
rmsd_two_sphere2.py

Two-sphere RMSD analysis.
Produces:
 - aligned_structures/ (if save_aligned True)
 - rmsd_summary_two_sphere.csv    (Global/Pocket/Allosteric RMSD; Pocket/Allosteric have both backbone-only and all-atom (backbone+sidechain) columns)
 - residue_lists_two_sphere.csv   (per-model residue rows; backbone-only and all-atom Residue_RMSD columns)
 - per_atom_rmsd_two_sphere.csv   (per-model per-residue per-atom RMSD rows: backbone atoms N/CA/C/O plus sidechain atoms where present in both structures)
"""

from pathlib import Path
import os
import re
import sys
import csv
import datetime
import numpy as np
import argparse
from typing import List, Tuple, Dict, Any

from Bio.PDB import (
    PDBParser, MMCIFParser, Superimposer, PDBIO,
    is_aa, NeighborSearch, PPBuilder
)
from Bio import pairwise2


def _ligand_log_path(cwd="."):
    """Resolve the per-ligand log file: <LigandDir>/<LigandDir>.log.
    If cwd is a Relaxed/Nonrelaxed subdirectory, log to the ligand root above it
    so all stages touching one ligand accumulate in a single file.
    """
    d = Path(cwd).resolve()
    if d.name in ("Relaxed", "Nonrelaxed", "Combined"):
        ligand_dir = d.parent
    else:
        ligand_dir = d
    return ligand_dir / f"{ligand_dir.name}.log"


def _append_log(cwd, script, command, inputs, outputs, notes=None):
    path = _ligand_log_path(cwd)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as fh:
        fh.write(f"\n{'-'*70}\n[{ts}] {script}\n")
        fh.write(f"Directory : {Path(cwd).resolve()}\n")
        fh.write(f"Command   : {command}\n")
        if notes:
            fh.write(f"Notes     : {notes}\n")
        fh.write(f"Inputs ({len(inputs)}):\n")
        for i in inputs:
            fh.write(f"  - {i}\n")
        fh.write(f"Outputs ({len(outputs)}):\n")
        for o in outputs:
            fh.write(f"  - {o}\n")
        fh.write(f"{'-'*70}\n")


# Basic file / structure utils

def get_structure_paths(directory: str | Path) -> List[Path]:
    dir_path = Path(directory)
    files = sorted(list(dir_path.glob("*.pdb")) + list(dir_path.glob("*.cif")))
    if not files:
        raise FileNotFoundError(f"No structure files found in {dir_path}")
    return files


def load_structure(file_path: Path):
    """Load a PDB or CIF file using Biopython and return a Structure object."""
    if file_path.suffix.lower() == ".pdb":
        parser = PDBParser(QUIET=True)
    else:
        parser = MMCIFParser(QUIET=True)
    return parser.get_structure(file_path.stem, str(file_path))


def get_chain_from_structure(structure, chain_id: str):
    """Return the chain object with id chain_id from the first model."""
    model = next(structure.get_models())
    for chain in model.get_chains():
        if chain.id == chain_id:
            return chain
    raise ValueError(f"Chain {chain_id} not found in structure {structure.id}")


# Ligand detection / centroid

def detect_ligands(structure) -> Dict[str, np.ndarray]:
    """
    Detect non-amino-acid, non-water residues (ligands). 
    Return dict ligand_id -> Nx3 numpy array of atom coordinates.
    ligand_id format: RESNAME_chain_resseq (e.g. A1AC8_A_2311)
    """
    ligands = {}
    for model in structure:
        for chain in model:
            for residue in chain:
                if not is_aa(residue, standard=True) and residue.resname != "HOH":
                    coords = np.array([atom.get_coord() for atom in residue.get_atoms()], dtype=np.float32)
                    lig_id = f"{residue.resname}_{chain.id}_{residue.id[1]}"
                    ligands[lig_id] = coords
    return ligands


def select_main_ligand(ligands: Dict[str, np.ndarray], user_choice: str | None = None) -> Tuple[str, np.ndarray]:
    """
    Choose ligand: if user_choice provided and found, use it; else choose largest ligand.
    Returns (lig_id, coords).
    """
    if not ligands:
        raise ValueError("No ligands detected in the template structure.")
    if user_choice:
        if user_choice in ligands:
            return user_choice, ligands[user_choice]
        else:
            raise ValueError(f"Requested ligand '{user_choice}' not found among detected ligands: {list(ligands.keys())}")
    # default: largest (most atoms)
    lig_id, coords = max(ligands.items(), key=lambda kv: kv[1].shape[0])
    return lig_id, coords


def get_centroid(coords: np.ndarray) -> np.ndarray:
    return np.mean(coords, axis=0)


# Sequence matching utilities

def extract_chain_sequence(structure, chain_id: str) -> str:
    ppb = PPBuilder()
    chain = next((c for c in structure[0] if c.id == chain_id), None)
    if chain is None:
        return ""
    seq = "".join([str(pp.get_sequence()) for pp in ppb.build_peptides(chain)])
    return seq


def match_residues_by_sequence(ref_structure, mob_structure, chain_id="A"):
    """
    Global pairwise alignment (simple globalxx) to map residues.
    Returns list of (ref_residue, mob_residue) pairs (Biopython Residue objects),
    in aligned order (only matched positions).
    """
    ref_seq = extract_chain_sequence(ref_structure, chain_id)
    mob_seq = extract_chain_sequence(mob_structure, chain_id)
    if not ref_seq or not mob_seq:
        raise ValueError(f"Could not extract sequences for chain {chain_id}")

    aln = pairwise2.align.globalxx(ref_seq, mob_seq, one_alignment_only=True)[0]
    ref_chain = next(c for c in ref_structure[0] if c.id == chain_id)
    mob_chain = next(c for c in mob_structure[0] if c.id == chain_id)

    ref_residues = [r for r in ref_chain if is_aa(r, standard=True) and "CA" in r]
    mob_residues = [r for r in mob_chain if is_aa(r, standard=True) and "CA" in r]

    mapping = []
    ri = mi = 0
    for r_char, m_char in zip(aln.seqA, aln.seqB):
        if r_char != "-" and m_char != "-":
            mapping.append((ref_residues[ri], mob_residues[mi]))
        if r_char != "-":
            ri += 1
        if m_char != "-":
            mi += 1
    return mapping


# Atom order helpers

def sorted_backbone_atoms(residue):
    """Return backbone atoms in consistent order (N, CA, C, O) when present."""
    order = ["N", "CA", "C", "O"]
    return [residue[a] for a in order if a in residue]


def matched_all_heavy_atoms(ref_res, mob_res):
    """Return (ref_atoms, mob_atoms): all non-hydrogen atoms (backbone +
    sidechain) present in BOTH residues, in matching sorted order. Used for
    the all-atom RMSD metrics added alongside the backbone-only ones.
    """
    ref_names = {a.get_name() for a in ref_res if not a.get_name().startswith("H")}
    mob_names = {a.get_name() for a in mob_res if not a.get_name().startswith("H")}
    common = sorted(ref_names & mob_names)
    return [ref_res[n] for n in common], [mob_res[n] for n in common]


# RMSD computations

def compute_global_superposition_and_rms(ref_structure, mob_structure, mapping):
    """
    Use Superimposer on matched CA atoms to align mob_structure onto ref_structure.
    Returns (rms, rotran) and applies transform to mob_structure atoms in-place.
    """
    ref_atoms = [pair[0]["CA"] for pair in mapping]
    mob_atoms = [pair[1]["CA"] for pair in mapping]
    sup = Superimposer()
    sup.set_atoms(ref_atoms, mob_atoms)
    sup.apply(mob_structure.get_atoms())  # apply to all atoms in mob_structure
    return sup.rms, sup.rotran


def residue_backbone_rmsd(ref_res, mob_res):
    """
    Compute RMSD between backbone atoms (N,CA,C,O) of a residue pair.
    Returns np.nan if no common backbone atoms.
    """
    ref_bb = sorted_backbone_atoms(ref_res)
    mob_bb = sorted_backbone_atoms(mob_res)
    if len(ref_bb) == 0 or len(ref_bb) != len(mob_bb):
        return np.nan
    ref_coords = np.array([a.coord for a in ref_bb])
    mob_coords = np.array([a.coord for a in mob_bb])
    diffs = ref_coords - mob_coords
    return float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))  # RMSD over backbone atoms


def residue_all_atom_rmsd(ref_res, mob_res):
    """
    Compute RMSD between all heavy atoms (backbone + sidechain) of a residue
    pair. Added alongside residue_backbone_rmsd() above, not a replacement
    for it. Returns np.nan if no common heavy atoms.
    """
    ref_atoms, mob_atoms = matched_all_heavy_atoms(ref_res, mob_res)
    if len(ref_atoms) == 0:
        return np.nan
    ref_coords = np.array([a.coord for a in ref_atoms])
    mob_coords = np.array([a.coord for a in mob_atoms])
    diffs = ref_coords - mob_coords
    return float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))


def region_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="pocket"):
    """
    Compute RMSD for region using mapping:
    - "pocket": residues with dist <= inner_radius
    - "allosteric": residues with inner_radius < dist <= outer_radius
    Uses matched residues' backbone atoms, concatenates atoms across residues, and computes single RMSD.
    """
    ref_coords = []
    mob_coords = []
    for ref_res, mob_res in mapping:
        if "CA" not in ref_res or "CA" not in mob_res:
            continue
        dist = np.linalg.norm(ref_res["CA"].coord - centroid)
        if region == "pocket":
            use = (dist <= inner_radius)
        else:
            use = (inner_radius < dist <= outer_radius)
        if not use:
            continue
        ref_bb = sorted_backbone_atoms(ref_res)
        mob_bb = sorted_backbone_atoms(mob_res)
        if len(ref_bb) != len(mob_bb) or len(ref_bb) == 0:
            continue
        ref_coords.extend([a.coord for a in ref_bb])
        mob_coords.extend([a.coord for a in mob_bb])
    if not ref_coords:
        return np.nan
    ref_arr = np.array(ref_coords)
    mob_arr = np.array(mob_coords)
    diffs = ref_arr - mob_arr
    return float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))


def region_all_atom_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="pocket"):
    """
    Same region selection as region_rmsd_from_mapping() above, but using all
    heavy atoms (backbone + sidechain) per residue instead of backbone only.
    Added alongside, not a replacement.
    """
    ref_coords = []
    mob_coords = []
    for ref_res, mob_res in mapping:
        if "CA" not in ref_res or "CA" not in mob_res:
            continue
        dist = np.linalg.norm(ref_res["CA"].coord - centroid)
        if region == "pocket":
            use = (dist <= inner_radius)
        else:
            use = (inner_radius < dist <= outer_radius)
        if not use:
            continue
        ref_atoms, mob_atoms = matched_all_heavy_atoms(ref_res, mob_res)
        if not ref_atoms:
            continue
        ref_coords.extend([a.coord for a in ref_atoms])
        mob_coords.extend([a.coord for a in mob_atoms])
    if not ref_coords:
        return np.nan
    ref_arr = np.array(ref_coords)
    mob_arr = np.array(mob_coords)
    diffs = ref_arr - mob_arr
    return float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))


# Residue & per-atom listing (per model)

def get_pocket_and_allosteric_residues_with_rmsd(mapping, centroid, inner_radius, outer_radius, model_name):
    """
    For each matched residue:
      - compute distance to ligand centroid
      - compute per-residue RMSD
      - compute per-atom RMSDs
      - assign region: Pocket or Allosteric
    Returns (pocket_list, allosteric_list)
    """
    pocket = []
    allosteric = []

    for ref_res, mob_res in mapping:
        if "CA" not in ref_res or "CA" not in mob_res:
            continue

        dist = float(np.linalg.norm(ref_res["CA"].coord - centroid))
        res_rmsd = residue_backbone_rmsd(ref_res, mob_res)
        res_rmsd_all_atom = residue_all_atom_rmsd(ref_res, mob_res)

        per_atom = {}
        for atom_name in ["N", "CA", "C", "O"]:
            if atom_name in ref_res and atom_name in mob_res:
                per_atom[atom_name] = float(
                    np.linalg.norm(ref_res[atom_name].coord - mob_res[atom_name].coord)
                )
            else:
                per_atom[atom_name] = np.nan

        # Sidechain atoms, added alongside the backbone-only listing above:
        # only atoms present in both structures are included, since sidechain
        # composition varies by residue/rotamer and there's no fixed
        # reference list to fall back to like N/CA/C/O.
        ref_sc_names = {a.get_name() for a in ref_res if not a.get_name().startswith("H") and a.get_name() not in ("N", "CA", "C", "O")}
        mob_sc_names = {a.get_name() for a in mob_res if not a.get_name().startswith("H") and a.get_name() not in ("N", "CA", "C", "O")}
        for atom_name in sorted(ref_sc_names & mob_sc_names):
            per_atom[atom_name] = float(
                np.linalg.norm(ref_res[atom_name].coord - mob_res[atom_name].coord)
            )

        # Build entry dict
        region = "Pocket" if dist <= inner_radius else (
            "Allosteric" if inner_radius < dist <= outer_radius else None
        )

        if region is None:
            continue  # outside regions — ignore

        entry = {
            "Model": model_name,
            "Region": region,
            "resnum": ref_res.id[1],
            "resname": ref_res.resname,
            "distance": dist,
            "residue_rmsd": res_rmsd,
            "residue_rmsd_all_atom": res_rmsd_all_atom,
            "per_atom": per_atom
        }

        if region == "Pocket":
            pocket.append(entry)
        else:
            allosteric.append(entry)

    return pocket, allosteric


# CSV writers

def save_rmsd_summary_csv(structure_paths, global_rmsds, pocket_rmsds, allosteric_rmsds,
                           pocket_rmsds_all_atom, allosteric_rmsds_all_atom,
                           ref_name, lig_id, radius, out_csv):
    outer_radius = radius + 5.0
    header = [
        "Model",
        "Global_RMSD",
        f"Pocket_RMSD_{radius}A",
        f"Allosteric_RMSD_{outer_radius}A",
        # All-atom (backbone + sidechain) columns, added alongside the
        # backbone-only ones above -- not a replacement for them.
        f"Pocket_RMSD_AllAtom_{radius}A",
        f"Allosteric_RMSD_AllAtom_{outer_radius}A",
        "Reference",
        "Ligand"
    ]
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for path, g, p, a, p_aa, a_aa in zip(structure_paths, global_rmsds, pocket_rmsds, allosteric_rmsds,
                                              pocket_rmsds_all_atom, allosteric_rmsds_all_atom):
            writer.writerow([
                os.path.basename(path),
                f"{g:.3f}" if not np.isnan(g) else "",
                f"{p:.3f}" if not np.isnan(p) else "",
                f"{a:.3f}" if not np.isnan(a) else "",
                f"{p_aa:.3f}" if not np.isnan(p_aa) else "",
                f"{a_aa:.3f}" if not np.isnan(a_aa) else "",
                ref_name,
                lig_id
            ])


def save_residue_list_csv(all_entries, out_csv):
    """
    Save all residues into one CSV with correct region labels.
    """
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Model", "Region", "Residue_Number", "Residue_Name",
            "Distance_from_Centroid", "Residue_RMSD", "Residue_RMSD_AllAtom"
        ])

        for e in all_entries:
            aa = e.get("residue_rmsd_all_atom", np.nan)
            writer.writerow([
                e["Model"],
                e["Region"],
                e["resnum"],
                e["resname"],
                f"{e['distance']:.3f}",
                f"{(e['residue_rmsd']):.3f}" if not np.isnan(e['residue_rmsd']) else "",
                f"{aa:.3f}" if not np.isnan(aa) else ""
            ])

def save_per_atom_csv(all_entries, out_csv):
    """
    Save per-atom RMSDs for each residue entry: backbone atoms (N,CA,C,O,
    always present) plus sidechain atoms (only when present in both the
    reference and mobile residue). Each entry -> multiple rows (one per
    atom present). Columns: Model, Residue_Number, Residue_Name, Atom_Name, Atom_RMSD
    """
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Model", "Residue_Number", "Residue_Name", "Atom_Name", "Atom_RMSD"])
        for e in all_entries:
            model = e["Model"]
            resnum = e["resnum"]
            resname = e["resname"]
            for atom_name, atom_rmsd in e["per_atom"].items():
                writer.writerow([model, resnum, resname, atom_name, f"{atom_rmsd:.3f}" if not np.isnan(atom_rmsd) else ""])


# Aligned structure saver

def save_aligned_structure(structure, out_dir, out_name):
    """Save structure to out_dir/aligned_{out_name}.pdb (PDB format)."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"aligned_{out_name}")
    io = PDBIO()
    io.set_structure(structure)
    # try to save as PDB; if structure came from CIF it still can be saved as PDB
    io.save(out_path)


# Main workflow

def superimpose_all_to_template(structure_paths: List[Path],
                                template_idx: int = 0,
                                chain_id: str = "A",
                                save_aligned: bool = True,
                                radius: float = 10.0,
                                delta: float = 5.0,
                                ligand_choice: str | None = None):
    """
    Main processing wrapper. Returns:
      (global_rmsds, pocket_rmsds, allosteric_rmsds,
       pocket_rmsds_all_atom, allosteric_rmsds_all_atom, ref_name, lig_id,
       all_residue_entries (list), all_per_atom_entries (list), template_pocket_entries, template_allosteric_entries)
    """

    # ---------- template setup ----------
    ref_path = structure_paths[template_idx]
    ref_name = os.path.basename(ref_path)
    ref_structure = load_structure(ref_path)

    # detect ligand in template
    ligands = detect_ligands(ref_structure)
    lig_id, lig_coords = select_main_ligand(ligands, ligand_choice)
    centroid = get_centroid(lig_coords)

    inner_radius = radius
    outer_radius = radius + delta

    # Prepare accumulators
    global_rmsds = []
    pocket_rmsds = []
    allosteric_rmsds = []
    pocket_rmsds_all_atom = []
    allosteric_rmsds_all_atom = []
    all_residue_entries = []   # list of dicts across all models (pocket+allosteric)
    all_per_atom_entries = []  # list of dicts across all models (for per-atom CSV)
    template_pocket_entries = []
    template_allosteric_entries = []

    print(f"\nTemplate: {ref_name} | Ligand: {lig_id}")
    print(f"Radii: {inner_radius} Å (pocket), {outer_radius} Å (allosteric)\n")

    # Precompute reference mapping once (we will use this to select residues consistently)
    # For per-model mapping we still run sequence alignment per model to get exact pairs.
    # But to get template pocket list we can use a mapping of template to itself.
    # Build dummy mapping of ref to ref by using match_residues_by_sequence with same structure.
    template_mapping = match_residues_by_sequence(ref_structure, ref_structure, chain_id)

    # template pocket/allosteric (annotated with ref_name)
    template_pocket_entries, template_allosteric_entries = get_pocket_and_allosteric_residues_with_rmsd(
        template_mapping, centroid, inner_radius, outer_radius, ref_name
    )

    # Loop through every structure (including template)
    for path in structure_paths:
        model_name = os.path.basename(path)
        mob_structure = load_structure(path)

        # match by sequence to get mapping between template and this mobile model
        try:
            mapping = match_residues_by_sequence(ref_structure, mob_structure, chain_id)
        except Exception as e:
            # mapping failed for this model: skip and report NaNs
            print(f"Warning: could not map residues for model {model_name}: {e}")
            global_rmsds.append(np.nan)
            pocket_rmsds.append(np.nan)
            allosteric_rmsds.append(np.nan)
            pocket_rmsds_all_atom.append(np.nan)
            allosteric_rmsds_all_atom.append(np.nan)
            continue

        # Apply global superposition (align mob onto ref) using CA mapping
        g_rms, rotran = compute_global_superposition_and_rms(ref_structure, mob_structure, mapping)

        # After apply, mapping's mob_res positions are updated (since superimposer applied mob_structure atoms)
        # Compute region RMSDs (pocket and allosteric) using mapping
        pocket_rms = region_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="pocket")
        allosteric_rms = region_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="allosteric")
        # All-atom (backbone + sidechain) versions, added alongside the
        # backbone-only ones above.
        pocket_rms_all_atom = region_all_atom_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="pocket")
        allosteric_rms_all_atom = region_all_atom_rmsd_from_mapping(mapping, centroid, inner_radius, outer_radius, region="allosteric")

        # Store summary RMSDs
        global_rmsds.append(g_rms)
        pocket_rmsds.append(pocket_rms)
        allosteric_rmsds.append(allosteric_rms)
        pocket_rmsds_all_atom.append(pocket_rms_all_atom)
        allosteric_rmsds_all_atom.append(allosteric_rms_all_atom)

        # Save aligned structure file if requested
        if save_aligned:
            save_aligned_structure(mob_structure, os.path.join(os.path.dirname(path), "aligned_structures"), model_name)

        # For per-residue and per-atom records, compute pocket/allosteric entries for this model
        pocket_entries, allosteric_entries = get_pocket_and_allosteric_residues_with_rmsd(
            mapping, centroid, inner_radius, outer_radius, model_name
        )

        # Append to global lists
        all_residue_entries.extend(pocket_entries)
        all_residue_entries.extend(allosteric_entries)
        # per-atom entries: keep the same dict but with per_atom field expanded and include model/resnum/resname
        all_per_atom_entries.extend(pocket_entries)
        all_per_atom_entries.extend(allosteric_entries)

        # Console printout
        print(f"{model_name:35s} | Global: {g_rms:6.3f} Å | Pocket: {pocket_rms:6.3f} Å | Allosteric: {allosteric_rms:6.3f} Å")

    return (global_rmsds, pocket_rmsds, allosteric_rmsds,
            pocket_rmsds_all_atom, allosteric_rmsds_all_atom,
            ref_name, lig_id,
            all_residue_entries, all_per_atom_entries,
            template_pocket_entries, template_allosteric_entries)


# Matplotlib / Seaborn visualization (Terminal-friendly)

def safe_tight_layout(bottom_pad=0.35, left_pad=0.06, right_pad=0.98, top_pad=0.92):
    """
    A safer replacement for tight_layout() when many x-tick labels overflow.
    Automatically expands bottom spacing depending on label count.
    """
    import matplotlib.pyplot as plt
    fig = plt.gcf()
    ax = plt.gca()

    # Count tick labels
    n_xticks = len(ax.get_xticklabels())

    # Expand padding for large numbers of labels
    if n_xticks > 40:
        bottom_pad = 0.45
    if n_xticks > 80:
        bottom_pad = 0.55
    if n_xticks > 150:
        bottom_pad = 0.65

    fig.subplots_adjust(bottom=bottom_pad, left=left_pad,
                        right=right_pad, top=top_pad)

def _safe_read_csv(pd, path):
    """Read a CSV if it exists and is non-empty, else return None."""
    try:
        if path.exists() and path.stat().st_size > 0:
            return pd.read_csv(path)
    except Exception:
        pass
    return None


def _padded_range(values, pad_frac=0.05):
    """Min/max with a little headroom, for a shared y-axis across plots."""
    values = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not values:
        return None
    lo, hi = min(values), max(values)
    pad = (hi - lo) * pad_frac or 0.1
    return (lo - pad, hi + pad)


def _display_model_label(model_name):
    """Shorten a model filename for plot titles/legends: keep up to and
    including the rank (R<N>), dropping any trailing seed suffix and file
    extension, e.g. 'rel_E1135K_R1_S23.pdb' -> 'rel_E1135K_R1'. Names
    without an _R<N> segment (e.g. a .cif reference) are left unchanged.
    Display-only: filenames on disk are unaffected.
    """
    return re.sub(r"(_R\d+).*$", r"\1", model_name)


def _short_rmsd_label(col_name):
    """Shorten an RMSD summary column name into a compact, two-line x-axis
    label, e.g. 'Pocket_RMSD_AllAtom_10.0A' -> 'Pocket\n(10.0 Å)' and
    'Global_RMSD' -> 'Global'. Keeps the violin plots' x-axis labels short
    enough to sit flat (no rotation needed, so nothing overlaps) regardless
    of how the underlying column naming evolves.
    """
    m = re.match(r"^(Global|Pocket|Allosteric)_RMSD(?:_AllAtom)?(?:_([\d.]+)A)?$", col_name)
    if not m:
        return col_name
    region, radius = m.groups()
    return f"{region}\n({radius} Å)" if radius else region


def _atom_delta_values(df_atom, wt_name):
    """All (model - WT) atom-level deltas, for shared y-limit calculations.
    Expects df_atom to already have a numeric 'Residue_Number_sort' column.
    """
    df_wt = df_atom[df_atom["Model"] == wt_name].set_index(["Residue_Number_sort", "Atom_Name"])["Atom_RMSD"]
    values = []
    for model in df_atom["Model"].unique():
        if model == wt_name:
            continue
        sub = df_atom[df_atom["Model"] == model]
        wt_vals = sub.set_index(["Residue_Number_sort", "Atom_Name"]).index.map(df_wt)
        delta = sub["Atom_RMSD"].to_numpy() - wt_vals.to_numpy(dtype=float)
        values.extend(v for v in delta if v == v)  # drop NaN
    return values


def _residue_delta_values(df_res, res_col, wt_name):
    """All (model - WT) residue-level deltas, for shared y-limit calculations.
    Expects df_res to already have a numeric 'Residue_Number_sort' column.
    """
    df_wt = df_res[df_res["Model"] == wt_name].set_index("Residue_Number_sort")[res_col]
    values = []
    for model in df_res["Model"].unique():
        if model == wt_name:
            continue
        sub = df_res[df_res["Model"] == model]
        wt_vals = sub["Residue_Number_sort"].map(df_wt)
        delta = sub[res_col].to_numpy() - wt_vals.to_numpy(dtype=float)
        values.extend(v for v in delta if v == v)  # drop NaN
    return values


def generate_plots(out_dir=".", show_plots=False, figsize_base= (12,4), peer_dir=None, wt_subtraction=False):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set(style="whitegrid", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 140

    out_dir = Path(out_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # --- Filenames ---
    summary_csv = os.path.join(out_dir, "rmsd_summary_two_sphere.csv")
    residue_csv = os.path.join(out_dir, "residue_lists_two_sphere.csv")
    atom_csv = os.path.join(out_dir, "per_atom_rmsd_two_sphere.csv")

    print(f"\nLoading CSV files:\n  {summary_csv}\n  {residue_csv}\n  {atom_csv}\n")
    df_rmsd = pd.read_csv(summary_csv)
    df_res = pd.read_csv(residue_csv)
    df_atom = pd.read_csv(atom_csv)

    # Peer directory (e.g. Nonrelaxed when this run is Relaxed): loaded only
    # to widen the y-axis ranges below so both runs' plots share one scale.
    peer_df_rmsd = peer_df_res = peer_df_atom = None
    if peer_dir is not None:
        peer_dir = Path(peer_dir)
        peer_df_rmsd = _safe_read_csv(pd, peer_dir / "rmsd_summary_two_sphere.csv")
        peer_df_res = _safe_read_csv(pd, peer_dir / "residue_lists_two_sphere.csv")
        peer_df_atom = _safe_read_csv(pd, peer_dir / "per_atom_rmsd_two_sphere.csv")

    # 1. Violin plot (Global / Pocket / Allosteric RMSDs)

    global_col = next(c for c in df_rmsd.columns if c.lower() == "global_rmsd")
    pocket_col = next(c for c in df_rmsd.columns if "pocket" in c.lower())
    allosteric_col = next(c for c in df_rmsd.columns if "allosteric" in c.lower())

    # Exclude the reference/template structure (RMSD-to-self is always 0 and
    # skews the distributions) from the violin plot only.
    df_rmsd_novel = df_rmsd[df_rmsd["Model"] != df_rmsd["Reference"]]

    df_long = pd.melt(
        df_rmsd_novel,
        id_vars=["Model"],
        value_vars=[global_col, pocket_col, allosteric_col],
        var_name="RMSD_Type",
        value_name="RMSD"
    ).dropna()
    df_long["Model"] = df_long["Model"].apply(_display_model_label)

    violin_values = df_long["RMSD"].tolist()
    if peer_df_rmsd is not None:
        peer_novel = peer_df_rmsd[peer_df_rmsd["Model"] != peer_df_rmsd["Reference"]]
        peer_long = pd.melt(
            peer_novel,
            id_vars=["Model"],
            value_vars=[global_col, pocket_col, allosteric_col],
            var_name="RMSD_Type",
            value_name="RMSD"
        ).dropna()
        violin_values += peer_long["RMSD"].tolist()
    violin_ylim = _padded_range(violin_values)

    plt.figure(figsize=(12,6))

    violin_order = [global_col, pocket_col, allosteric_col]

    sns.violinplot(
        data=df_long,
        x="RMSD_Type",
        y="RMSD",
        order=violin_order,
        inner=None,
        color="lightgray",
        cut=0,
        bw_adjust=0.5   # Smaller = pointier violins
    )

    points = sns.stripplot(
        data=df_long,
        x="RMSD_Type",
        y="RMSD",
        order=violin_order,
        hue="Model",
        dodge=False,
        jitter=True,
        size=4,
        alpha=0.8,
    )

    plt.title("Global / Pocket / Allosteric RMSD Distributions")
    plt.ylabel("RMSD (Å)")
    plt.xlabel("")
    plt.xticks(range(len(violin_order)), [_short_rmsd_label(c) for c in violin_order])
    if violin_ylim:
        plt.ylim(*violin_ylim)

    handles, labels = points.get_legend_handles_labels()
    plt.legend(
        handles, labels,
        title="Model",
        bbox_to_anchor=(1.02,1),
        loc="upper left",
    )

    plt.tight_layout(rect=[0,0,0.85,1])
    plt.savefig(str(plots_dir / "rmsd_violin_models.png"),
        dpi=200,
        bbox_inches="tight")

    if show_plots:
        plt.show()
    plt.close()

    # 1b. Same violin plot, but using the all-atom (backbone + sidechain)
    # Pocket/Allosteric columns instead of the backbone-only ones above.
    # Saved as a separate file, added alongside -- not a replacement.
    pocket_aa_col = next((c for c in df_rmsd.columns if "Pocket" in c and "AllAtom" in c), None)
    allosteric_aa_col = next((c for c in df_rmsd.columns if "Allosteric" in c and "AllAtom" in c), None)

    if pocket_aa_col and allosteric_aa_col:
        df_long_aa = pd.melt(
            df_rmsd_novel,
            id_vars=["Model"],
            value_vars=[global_col, pocket_aa_col, allosteric_aa_col],
            var_name="RMSD_Type",
            value_name="RMSD"
        ).dropna()
        df_long_aa["Model"] = df_long_aa["Model"].apply(_display_model_label)

        violin_values_aa = df_long_aa["RMSD"].tolist()
        if peer_df_rmsd is not None:
            peer_novel_aa = peer_df_rmsd[peer_df_rmsd["Model"] != peer_df_rmsd["Reference"]]
            peer_long_aa = pd.melt(
                peer_novel_aa,
                id_vars=["Model"],
                value_vars=[global_col, pocket_aa_col, allosteric_aa_col],
                var_name="RMSD_Type",
                value_name="RMSD"
            ).dropna()
            violin_values_aa += peer_long_aa["RMSD"].tolist()
        violin_ylim_aa = _padded_range(violin_values_aa)

        plt.figure(figsize=(12,6))

        violin_order_aa = [global_col, pocket_aa_col, allosteric_aa_col]

        sns.violinplot(
            data=df_long_aa,
            x="RMSD_Type",
            y="RMSD",
            order=violin_order_aa,
            inner=None,
            color="lightgray",
            cut=0,
            bw_adjust=0.5
        )

        points_aa = sns.stripplot(
            data=df_long_aa,
            x="RMSD_Type",
            y="RMSD",
            order=violin_order_aa,
            hue="Model",
            dodge=False,
            jitter=True,
            size=4,
            alpha=0.8,
        )

        plt.title("Global / Pocket / Allosteric RMSD Distributions (All-Atom)")
        plt.ylabel("RMSD (Å)")
        plt.xlabel("")
        # Short two-line labels (e.g. "Pocket\n(10.0 Å)") instead of the raw,
        # long column names -- these sit flat with no rotation needed, so
        # nothing overlaps regardless of how many characters the column
        # naming happens to have.
        plt.xticks(range(len(violin_order_aa)), [_short_rmsd_label(c) for c in violin_order_aa])
        if violin_ylim_aa:
            plt.ylim(*violin_ylim_aa)

        handles_aa, labels_aa = points_aa.get_legend_handles_labels()
        plt.legend(
            handles_aa, labels_aa,
            title="Model",
            bbox_to_anchor=(1.02,1),
            loc="upper left",
        )

        plt.tight_layout(rect=[0,0,0.85,1])
        plt.savefig(str(plots_dir / "rmsd_violin_models_allatom.png"),
            dpi=200,
            bbox_inches="tight")

        if show_plots:
            plt.show()
        plt.close()

    # 2. Per-model atom-level RMSD line plots -- backbone atoms only
    # (N,CA,C,O; ~250 points/model). Split from the all-atom version in 2b
    # below: backbone-only used to be ~250 points/model, but once sidechain
    # atoms were added to the same CSV this plot silently grew to ~500
    # points/model, which is too dense to read in one figure.
    atom_order = {"N": 0, "CA": 1, "C": 2, "O": 3}

    df_atom["Residue_Number_sort"] = pd.to_numeric(df_atom["Residue_Number"], errors="coerce")
    df_atom["Atom_Order"] = df_atom["Atom_Name"].map(atom_order).fillna(99).astype(int)
    df_atom["res_atom_label"] = df_atom.apply(
        lambda r: f"{int(r['Residue_Number'])}_{r['Residue_Name']}_{r['Atom_Name']}", axis=1
    )

    df_atom_bb = df_atom[df_atom["Atom_Name"].isin(["N", "CA", "C", "O"])].copy()
    df_atom_bb_sorted = df_atom_bb.sort_values(["Residue_Number_sort", "Atom_Order"])
    x_order_bb = df_atom_bb_sorted["res_atom_label"].drop_duplicates().tolist()

    models = df_atom["Model"].unique()

    # Shared y-axis across every model's plot (and the peer directory's, if
    # given) so atom RMSD magnitudes can be compared directly across figures.
    atom_values_bb = df_atom_bb["Atom_RMSD"].tolist()
    if peer_df_atom is not None:
        peer_atom_bb = peer_df_atom[peer_df_atom["Atom_Name"].isin(["N", "CA", "C", "O"])]
        atom_values_bb += peer_atom_bb["Atom_RMSD"].tolist()
    atom_ylim_bb = _padded_range(atom_values_bb)

    for model in models:
        sub = df_atom_bb[df_atom_bb["Model"] == model].copy()
        if sub.empty:
            continue

        sub["res_atom_label"] = pd.Categorical(sub["res_atom_label"], categories=x_order_bb, ordered=True)
        sub = sub.sort_values("res_atom_label")

        labels = sub["res_atom_label"].tolist()
        xs = np.arange(len(labels))
        num_labels = len(labels)

        # Every label is shown (no thinning) at 90 deg rotation, each rotated
        # label's footprint is roughly one font-height wide regardless of
        # string length, so the figure just needs enough width per label.
        fig, ax = plt.subplots(figsize=(max(12, num_labels * 0.18), 4))

        # Points only (no connecting line): residues are discrete categories,
        # not a continuum, so a line implies a trend that isn't there.
        ax.plot(xs, sub["Atom_RMSD"], marker="o", linestyle="none", markersize=4)
        ax.set_ylabel("Atom RMSD (Å)")
        ax.set_title("Atom RMSD per Residue (Backbone) — {}".format(_display_model_label(model)))
        if atom_ylim_bb:
            ax.set_ylim(*atom_ylim_bb)
        # Tight x-limits: matplotlib's default autoscale margin (5% of the
        # data range) becomes a wide empty gutter on either side once the
        # figure is this wide -- pin the range to the data instead.
        ax.set_xlim(-0.5, num_labels - 0.5)

        # Secondary axis for readable labels
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, rotation=90, fontsize=9)

        fig.tight_layout()
        fname = "atom_rmsd_line_{}.png".format(model).replace(os.sep, "_")
        plt.savefig(str(plots_dir / fname), dpi=200, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close()

    # 2b. Same atom-level plots, but including sidechain atoms too (all
    # heavy atoms: backbone + sidechain, ~500 points/model). Saved as
    # separate files, added alongside -- not a replacement for 2 above.
    df_atom_sorted = df_atom.sort_values(["Residue_Number_sort", "Atom_Order"])
    x_order_aa = df_atom_sorted["res_atom_label"].drop_duplicates().tolist()

    atom_values_aa = df_atom["Atom_RMSD"].tolist()
    if peer_df_atom is not None:
        atom_values_aa += peer_df_atom["Atom_RMSD"].tolist()
    atom_ylim_aa = _padded_range(atom_values_aa)

    for model in models:
        sub = df_atom[df_atom["Model"] == model].copy()
        if sub.empty:
            continue

        sub["res_atom_label"] = pd.Categorical(sub["res_atom_label"], categories=x_order_aa, ordered=True)
        sub = sub.sort_values("res_atom_label")

        labels = sub["res_atom_label"].tolist()
        xs = np.arange(len(labels))
        num_labels = len(labels)

        fig, ax = plt.subplots(figsize=(max(12, num_labels * 0.18), 4))

        ax.plot(xs, sub["Atom_RMSD"], marker="o", linestyle="none", markersize=4)
        ax.set_ylabel("Atom RMSD (Å)")
        ax.set_title("Atom RMSD per Residue (All-Atom) — {}".format(_display_model_label(model)))
        if atom_ylim_aa:
            ax.set_ylim(*atom_ylim_aa)
        ax.set_xlim(-0.5, num_labels - 0.5)

        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, rotation=90, fontsize=9)

        fig.tight_layout()
        fname = "atom_rmsd_allatom_line_{}.png".format(model).replace(os.sep, "_")
        plt.savefig(str(plots_dir / fname), dpi=200, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close()

    # 3. Per-model residue-level RMSD line plots
    res_col = next((c for c in df_res.columns if "rmsd" in c.lower()), None)
    if res_col is None:
        print("No residue RMSD column found! Skipping residue plots.")
        return

    df_res["Residue_Number_sort"] = pd.to_numeric(df_res["Residue_Number"], errors="coerce")
    df_res["res_label"] = df_res.apply(
        lambda r: f"{int(r['Residue_Number'])}_{r['Residue_Name']}", axis=1
    )

    df_res_sorted = df_res.sort_values("Residue_Number_sort")
    res_x_order = df_res_sorted["res_label"].drop_duplicates().tolist()

    models_res = df_res["Model"].unique()

    # Shared y-axis across every model's plot (and the peer directory's, if
    # given) so residue RMSD magnitudes can be compared directly across figures.
    res_values = df_res[res_col].tolist()
    if peer_df_res is not None:
        peer_res_col = next((c for c in peer_df_res.columns if "rmsd" in c.lower()), None)
        if peer_res_col is not None:
            res_values += peer_df_res[peer_res_col].tolist()
    res_ylim = _padded_range(res_values)

    for model in models_res:
        sub = df_res[df_res["Model"] == model].copy()
        if sub.empty:
            continue

        sub["res_label"] = pd.Categorical(sub["res_label"], categories=res_x_order, ordered=True)
        sub = sub.sort_values("res_label")

        labels = sub["res_label"].tolist()
        xs = np.arange(len(labels))
        num_labels = len(labels)

        # Every label is shown (no thinning) at 90 deg rotation, each rotated
        # label's footprint is roughly one font-height wide regardless of
        # string length, so the figure just needs enough width per label.
        fig, ax = plt.subplots(figsize=(max(12, num_labels * 0.18), 4))

        # Points only (no connecting line): residues are discrete categories,
        # not a continuum, so a line implies a trend that isn't there.
        ax.plot(xs, sub[res_col], marker="o", linestyle="none", markersize=5)
        ax.set_ylabel("Residue Backbone RMSD (Å)")
        ax.set_title("Residue RMSD — {}".format(_display_model_label(model)))
        if res_ylim:
            ax.set_ylim(*res_ylim)
        ax.set_xlim(-0.5, num_labels - 0.5)

        # Secondary axis for readable residue labels
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, rotation=90, fontsize=9)

        fig.tight_layout()
        fname = "residue_rmsd_line_{}.png".format(model).replace(os.sep, "_")
        plt.savefig(str(plots_dir / fname), dpi=200, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close()

    # 3b. Same residue-level plots, but using the all-atom (backbone +
    # sidechain) Residue_RMSD_AllAtom column instead of the backbone-only
    # one above. Saved as separate files, added alongside -- not a
    # replacement for the plots in section 3.
    res_col_aa = next((c for c in df_res.columns if "AllAtom" in c), None)
    if res_col_aa is not None:
        res_values_aa = df_res[res_col_aa].tolist()
        if peer_df_res is not None:
            peer_res_col_aa = next((c for c in peer_df_res.columns if "AllAtom" in c), None)
            if peer_res_col_aa is not None:
                res_values_aa += peer_df_res[peer_res_col_aa].tolist()
        res_ylim_aa = _padded_range(res_values_aa)

        for model in models_res:
            sub = df_res[df_res["Model"] == model].copy()
            if sub.empty:
                continue

            sub["res_label"] = pd.Categorical(sub["res_label"], categories=res_x_order, ordered=True)
            sub = sub.sort_values("res_label")

            labels = sub["res_label"].tolist()
            xs = np.arange(len(labels))
            num_labels = len(labels)

            fig, ax = plt.subplots(figsize=(max(12, num_labels * 0.18), 4))

            ax.plot(xs, sub[res_col_aa], marker="o", linestyle="none", markersize=5)
            ax.set_ylabel("Residue All-Atom RMSD (Å)")
            ax.set_title("Residue RMSD (All-Atom) — {}".format(_display_model_label(model)))
            if res_ylim_aa:
                ax.set_ylim(*res_ylim_aa)
            ax.set_xlim(-0.5, num_labels - 0.5)

            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks(xs)
            ax2.set_xticklabels(labels, rotation=90, fontsize=9)

            fig.tight_layout()
            fname = "residue_rmsd_allatom_line_{}.png".format(model).replace(os.sep, "_")
            plt.savefig(str(plots_dir / fname), dpi=200, bbox_inches="tight")
            if show_plots:
                plt.show()
            plt.close()

    # ============================================================
    # 4. WT-baseline ΔRMSD plots (atom + residue, backbone + all-atom).
    # Additive: only generated when wt_subtraction is requested, on top of
    # the absolute-value plots above (not a replacement for them), and only
    # when a WT model is actually present in this batch.
    # ============================================================
    if wt_subtraction:
        wt_candidates = [m for m in df_atom["Model"].unique() if "WT" in m.upper()]
        WT_NAME = wt_candidates[0] if wt_candidates else None

        if WT_NAME is None:
            print("WARNING: --wt_subtraction was requested but no WT model was found in this batch -- skipping delta plots.")
        else:
            print(f"Using WT baseline: {WT_NAME}")

            # --- 4. Atom-level delta plots (backbone) ---
            atom_delta_values_bb = _atom_delta_values(df_atom_bb, WT_NAME)
            if peer_df_atom is not None:
                peer_atom_bb = peer_df_atom[peer_df_atom["Atom_Name"].isin(["N", "CA", "C", "O"])].copy()
                peer_atom_bb["Residue_Number_sort"] = pd.to_numeric(peer_atom_bb["Residue_Number"], errors="coerce")
                peer_wt_candidates = [m for m in peer_atom_bb["Model"].unique() if "WT" in m.upper()]
                if peer_wt_candidates:
                    atom_delta_values_bb += _atom_delta_values(peer_atom_bb, peer_wt_candidates[0])
            atom_delta_ylim_bb = _padded_range(atom_delta_values_bb)

            df_wt_atom_bb = (
                df_atom_bb[df_atom_bb["Model"] == WT_NAME]
                .set_index(["Residue_Number_sort", "Atom_Name"])["Atom_RMSD"]
            )
            for model in models:
                if model == WT_NAME:
                    continue
                sub = df_atom_bb[df_atom_bb["Model"] == model].copy()
                if sub.empty:
                    continue

                sub["Atom_RMSD_WT"] = sub.set_index(["Residue_Number_sort", "Atom_Name"]).index.map(df_wt_atom_bb)
                sub["Delta_RMSD"] = sub["Atom_RMSD"] - sub["Atom_RMSD_WT"]
                sub = sub.sort_values(["Residue_Number_sort", "Atom_Order"])

                labels = [f"{int(r)}_{n}" for r, n in zip(sub["Residue_Number_sort"], sub["Atom_Name"])]
                xs = np.arange(len(labels))
                fig, ax = plt.subplots(figsize=(max(12, len(xs)*0.18), 4))
                ax.plot(xs, sub["Delta_RMSD"], marker="o", linestyle="none", markersize=4)
                ax.set_ylabel("Δ Atom RMSD vs WT (Å)")
                ax.set_title(f"Atom-level ΔRMSD (Backbone) — {_display_model_label(model)}")
                if atom_delta_ylim_bb:
                    ax.set_ylim(*atom_delta_ylim_bb)
                ax.set_xlim(-0.5, len(xs) - 0.5)

                ax2 = ax.twiny()
                ax2.set_xlim(ax.get_xlim())
                ax2.set_xticks(xs)
                ax2.set_xticklabels(labels, rotation=90, fontsize=9)

                fig.tight_layout()
                plt.savefig(plots_dir / f"atom_rmsd_delta_{model}.png", dpi=200)
                if show_plots:
                    plt.show()
                plt.close()

            # --- 4b. Atom-level delta plots (all-atom) ---
            atom_delta_values_aa = _atom_delta_values(df_atom, WT_NAME)
            if peer_df_atom is not None:
                peer_wt_candidates_aa = [m for m in peer_df_atom["Model"].unique() if "WT" in m.upper()]
                if peer_wt_candidates_aa:
                    peer_atom_aa = peer_df_atom.copy()
                    peer_atom_aa["Residue_Number_sort"] = pd.to_numeric(peer_atom_aa["Residue_Number"], errors="coerce")
                    atom_delta_values_aa += _atom_delta_values(peer_atom_aa, peer_wt_candidates_aa[0])
            atom_delta_ylim_aa = _padded_range(atom_delta_values_aa)

            df_wt_atom_aa = (
                df_atom[df_atom["Model"] == WT_NAME]
                .set_index(["Residue_Number_sort", "Atom_Name"])["Atom_RMSD"]
            )
            for model in models:
                if model == WT_NAME:
                    continue
                sub = df_atom[df_atom["Model"] == model].copy()
                if sub.empty:
                    continue

                sub["Atom_RMSD_WT"] = sub.set_index(["Residue_Number_sort", "Atom_Name"]).index.map(df_wt_atom_aa)
                sub["Delta_RMSD"] = sub["Atom_RMSD"] - sub["Atom_RMSD_WT"]
                sub = sub.sort_values(["Residue_Number_sort", "Atom_Order"])

                labels = [f"{int(r)}_{n}" for r, n in zip(sub["Residue_Number_sort"], sub["Atom_Name"])]
                xs = np.arange(len(labels))
                fig, ax = plt.subplots(figsize=(max(12, len(xs)*0.18), 4))
                ax.plot(xs, sub["Delta_RMSD"], marker="o", linestyle="none", markersize=4)
                ax.set_ylabel("Δ Atom RMSD vs WT (Å)")
                ax.set_title(f"Atom-level ΔRMSD (All-Atom) — {_display_model_label(model)}")
                if atom_delta_ylim_aa:
                    ax.set_ylim(*atom_delta_ylim_aa)
                ax.set_xlim(-0.5, len(xs) - 0.5)

                ax2 = ax.twiny()
                ax2.set_xlim(ax.get_xlim())
                ax2.set_xticks(xs)
                ax2.set_xticklabels(labels, rotation=90, fontsize=9)

                fig.tight_layout()
                plt.savefig(plots_dir / f"atom_rmsd_allatom_delta_{model}.png", dpi=200)
                if show_plots:
                    plt.show()
                plt.close()

            # --- 5. Residue-level delta plots (backbone) ---
            res_delta_values = _residue_delta_values(df_res, res_col, WT_NAME)
            if peer_df_res is not None:
                peer_res_col = next((c for c in peer_df_res.columns if "rmsd" in c.lower()), None)
                if peer_res_col is not None:
                    peer_res_wt = [m for m in peer_df_res["Model"].unique() if "WT" in m.upper()]
                    if peer_res_wt:
                        peer_res_copy = peer_df_res.copy()
                        peer_res_copy["Residue_Number_sort"] = pd.to_numeric(peer_res_copy["Residue_Number"], errors="coerce")
                        res_delta_values += _residue_delta_values(peer_res_copy, peer_res_col, peer_res_wt[0])
            res_delta_ylim = _padded_range(res_delta_values)

            df_wt_res = (
                df_res[df_res["Model"] == WT_NAME]
                .set_index("Residue_Number_sort")[res_col]
            )
            for model in models_res:
                if model == WT_NAME:
                    continue
                sub = df_res[df_res["Model"] == model].copy()
                if sub.empty:
                    continue

                sub["WT_RMSD"] = sub["Residue_Number_sort"].map(df_wt_res)
                sub["Delta_RMSD"] = sub[res_col] - sub["WT_RMSD"]
                sub = sub.sort_values("Residue_Number_sort")

                labels = [f"{int(r)}_{n}" for r, n in zip(sub["Residue_Number_sort"], sub["Residue_Name"])]
                xs = np.arange(len(labels))
                fig, ax = plt.subplots(figsize=(max(12, len(xs)*0.18), 4))
                ax.plot(xs, sub["Delta_RMSD"], marker="o", linestyle="none", markersize=5)
                ax.set_ylabel("Δ Residue RMSD vs WT (Å)")
                ax.set_title(f"Residue ΔRMSD — {_display_model_label(model)}")
                if res_delta_ylim:
                    ax.set_ylim(*res_delta_ylim)
                ax.set_xlim(-0.5, len(xs) - 0.5)

                ax2 = ax.twiny()
                ax2.set_xlim(ax.get_xlim())
                ax2.set_xticks(xs)
                ax2.set_xticklabels(labels, rotation=90, fontsize=9)

                fig.tight_layout()
                plt.savefig(plots_dir / f"residue_rmsd_delta_{model}.png", dpi=200)
                if show_plots:
                    plt.show()
                plt.close()

            # --- 5b. Residue-level delta plots (all-atom) ---
            if res_col_aa is not None:
                res_delta_values_aa = _residue_delta_values(df_res, res_col_aa, WT_NAME)
                if peer_df_res is not None:
                    peer_res_col_aa = next((c for c in peer_df_res.columns if "AllAtom" in c), None)
                    if peer_res_col_aa is not None:
                        peer_res_wt_aa = [m for m in peer_df_res["Model"].unique() if "WT" in m.upper()]
                        if peer_res_wt_aa:
                            peer_res_copy_aa = peer_df_res.copy()
                            peer_res_copy_aa["Residue_Number_sort"] = pd.to_numeric(peer_res_copy_aa["Residue_Number"], errors="coerce")
                            res_delta_values_aa += _residue_delta_values(peer_res_copy_aa, peer_res_col_aa, peer_res_wt_aa[0])
                res_delta_ylim_aa = _padded_range(res_delta_values_aa)

                df_wt_res_aa = (
                    df_res[df_res["Model"] == WT_NAME]
                    .set_index("Residue_Number_sort")[res_col_aa]
                )
                for model in models_res:
                    if model == WT_NAME:
                        continue
                    sub = df_res[df_res["Model"] == model].copy()
                    if sub.empty:
                        continue

                    sub["WT_RMSD_AllAtom"] = sub["Residue_Number_sort"].map(df_wt_res_aa)
                    sub["Delta_RMSD_AllAtom"] = sub[res_col_aa] - sub["WT_RMSD_AllAtom"]
                    sub = sub.sort_values("Residue_Number_sort")

                    labels = [f"{int(r)}_{n}" for r, n in zip(sub["Residue_Number_sort"], sub["Residue_Name"])]
                    xs = np.arange(len(labels))
                    fig, ax = plt.subplots(figsize=(max(12, len(xs)*0.18), 4))
                    ax.plot(xs, sub["Delta_RMSD_AllAtom"], marker="o", linestyle="none", markersize=5)
                    ax.set_ylabel("Δ Residue All-Atom RMSD vs WT (Å)")
                    ax.set_title(f"Residue ΔRMSD (All-Atom) — {_display_model_label(model)}")
                    if res_delta_ylim_aa:
                        ax.set_ylim(*res_delta_ylim_aa)
                    ax.set_xlim(-0.5, len(xs) - 0.5)

                    ax2 = ax.twiny()
                    ax2.set_xlim(ax.get_xlim())
                    ax2.set_xticks(xs)
                    ax2.set_xticklabels(labels, rotation=90, fontsize=9)

                    fig.tight_layout()
                    plt.savefig(plots_dir / f"residue_rmsd_allatom_delta_{model}.png", dpi=200)
                    if show_plots:
                        plt.show()
                    plt.close()

    print(f"All plots saved to: {plots_dir.resolve()}")


# Entrypoint / CLI

def _str2bool(value):
    """argparse type= helper: parse true/false (case-insensitive, plus
    common synonyms) into an actual bool, instead of argparse's default
    behavior of treating any non-empty string (including "false") as truthy.
    """
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if value.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got: {value!r}")


def main():
    parser = argparse.ArgumentParser(description="Two-sphere RMSD (pocket + allosteric) - clean rebuild")
    parser.add_argument("--dir", type=str, default=".", help="Directory with PDB/CIF files")
    parser.add_argument("--chain", type=str, default="A", help="Chain ID to use for alignment")
    parser.add_argument("--template_idx", type=int, default=0, help="Index of template structure in sorted list")
    parser.add_argument("--radius", type=float, default=10.0, help="Inner pocket radius (Å)")
    parser.add_argument("--delta", type=float, default=5.0, help="Outer radius increment (outer = inner + delta)")
    parser.add_argument("--ligand", type=str, default=None, help="Optional ligand identifier to use (e.g. A1AC8_A_2311).")
    parser.add_argument("--no-save-aligned", dest="save_aligned", action="store_false", help="Do not save aligned structures")
    parser.add_argument("--peer_dir", type=str, default=None, help="Sibling directory (e.g. the Nonrelaxed run when this is Relaxed) whose RMSD ranges should be folded into the y-axis scale, so plots from both runs are directly comparable")
    parser.add_argument("--wt_subtraction", type=_str2bool, default=False, help="true/false: also generate WT-baseline delta plots (atom + residue, backbone + all-atom) alongside the absolute-value ones, if a WT model is present in this batch")
    args = parser.parse_args()

    # Patch: ensure arg exists
    if not hasattr(args, "show_plots"):
        args.show_plots = False

    # gather structures
    structure_paths = get_structure_paths(args.dir)
    if len(structure_paths) < 1:
        raise ValueError("No structures found")

    # run analysis
    (global_rmsds, pocket_rmsds, allosteric_rmsds,
     pocket_rmsds_all_atom, allosteric_rmsds_all_atom,
     ref_name, lig_id,
     all_residue_entries, all_per_atom_entries,
     template_pocket_entries, template_allosteric_entries) = superimpose_all_to_template(
        structure_paths,
        template_idx=args.template_idx,
        chain_id=args.chain,
        save_aligned=args.save_aligned,
        radius=args.radius,
        delta=args.delta,
        ligand_choice=args.ligand
    )

    # Save outputs
    out_dir = Path(args.dir)
    out_summary = os.path.join(out_dir, "rmsd_summary_two_sphere.csv")
    save_rmsd_summary_csv(structure_paths, global_rmsds, pocket_rmsds, allosteric_rmsds,
                           pocket_rmsds_all_atom, allosteric_rmsds_all_atom,
                           ref_name, lig_id, args.radius, out_summary)
    print(f"\nSaved RMSD summary → {out_summary}")

    out_residues = os.path.join(out_dir, "residue_lists_two_sphere.csv")
    save_residue_list_csv(all_residue_entries, out_residues)  # we already merged pocket/allosteric into all_residue_entries
    print(f"Saved residue list → {out_residues}")

    out_atoms = os.path.join(out_dir, "per_atom_rmsd_two_sphere.csv")
    # all_per_atom_entries contains entries with per_atom dicts
    save_per_atom_csv(all_per_atom_entries, out_atoms)
    print(f"Saved per-atom RMSD list → {out_atoms}")
    print("\nGenerating plots...")
    generate_plots(out_dir=str(out_dir), show_plots=args.show_plots, peer_dir=args.peer_dir, wt_subtraction=args.wt_subtraction)

    plot_files = sorted(str(p) for p in (out_dir / "plots").glob("*.png"))
    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=str(out_dir),
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[str(p) for p in structure_paths],
        outputs=[out_summary, out_residues, out_atoms] + plot_files,
        notes=(f"reference={ref_name}; ligand={lig_id}; chain={args.chain}; "
               f"radius={args.radius}; delta={args.delta}; template_idx={args.template_idx}; "
               f"peer_dir={args.peer_dir}; wt_subtraction={args.wt_subtraction}"),
    )


if __name__ == "__main__":
    main()
