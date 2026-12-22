#!/usr/bin/env python3
"""
create_xy_restraints_updated.py

Generate AMBER PMEMD positional-restraint (.rst / NMR-style &rst) files from a
PDB structure, for any protein/ion channel -- not just this project's CaV1.2
system. Originally hardcoded to CaV1.2's own residue numbering; generalized so
residue ranges, atom selection, and restrained axes all come from an external
JSON config instead of being edited into the source.

Each restraint "set" in the config becomes one output .rst file containing
one &rst block per selected atom, restraining it to its own starting
position along the chosen axes (fxyz), with a force-constant placeholder
(rk3) to be substituted per equilibration/production stage later (see
pmemd24_t04_r1.srun.templ, which `sed`s this placeholder for each stage).

Usage:
    python create_xy_restraints_updated.py --pdb step5_input.pdb \\
        --config restraint_config_example_cav1.2.json --out-dir .

    # Quick one-off: restrain every protein atom (xy only), no config file
    python create_xy_restraints_updated.py --pdb system.pdb --all-atoms

See restraint_config_example_cav1.2.json for the config format; copy and
edit residue_ranges/fxyz for a different channel or protocol.
"""

import argparse
import json
import os
import sys
import warnings

from Bio import PDB
from Bio.PDB import PDBParser

# Suppress BioPython warnings for common PDB parsing issues
warnings.filterwarnings("ignore", category=PDB.PDBExceptions.PDBConstructionWarning)

# Standard protein atom names for validation
STANDARD_PROTEIN_ATOMS = {
    'N', 'CA', 'C', 'O', 'CB',  # Backbone and beta carbon
    'CG', 'CG1', 'CG2', 'CD', 'CD1', 'CD2', 'CE', 'CE1', 'CE2', 'CE3',  # Side chain carbons
    'CZ', 'CZ2', 'CZ3', 'CH2', 'NH1', 'NH2', 'ND1', 'ND2', 'NE', 'NE1', 'NE2',  # Side chain nitrogens
    'OG', 'OG1', 'OH', 'OD1', 'OD2', 'OE1', 'OE2', 'OXT',  # Side chain oxygens
    'CAT', 'CAY', 'CY', 'OY',
    'NT', 'NZ', 'OT1', 'OT2',
    'SG', 'SD', 'SE',  # Side chain sulfurs and selenium
    'H', 'H1', 'H2', 'H3', 'HA', 'HA2', 'HA3', 'HB', 'HB1', 'HB2', 'HB3',  # Hydrogens
    'HG', 'HG1', 'HG2', 'HG3', 'HD1', 'HD2', 'HD3', 'HE', 'HE1', 'HE2', 'HE3',
    'HZ', 'HZ1', 'HZ2', 'HZ3', 'HH', 'HH11', 'HH12', 'HH21', 'HH22',
    'HN', 'HNT', 'HA1', 'HH2', 'HT1', 'HT2', 'HT3', 'HY1', 'HY2', 'HY3',
    'HD11', 'HD12', 'HD13', 'HD21', 'HD22', 'HD23',
    'HG11', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23',
    'HE11', 'HE12', 'HE13', 'HE21', 'HE22', 'HE23'
}

# Standard 20 amino acid residue names plus common protonation variants
STANDARD_AMINO_ACIDS = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'MSE',  # Selenomethionine
    'HID', 'HIE', 'HIP',  # AMBER histidine protonation
    'HSD', 'HSE', 'HSP',  # CHARMM histidine protonation
    'CYX', 'CYM',         # Cysteine variants
    'ASH', 'GLH',         # Protonated Asp/Glu
    'LYN',                # Neutral lysine
    'AR0',                # Neutral arginine (rare)
    'ACE', 'NME', 'CT3', 'NT3',  # Terminal caps
}


def parse_pdb(pdb_file, use_pdb_numbers=True, selected_atoms=None):
    """
    Parses a PDB file to extract residue numbers and atom indices using BioPython.
    Only considers protein residues and filters out non-protein atoms.

    Args:
        pdb_file (str): Path to the PDB file.
        use_pdb_numbers (bool): Whether to use residue numbers directly from the PDB file.
        selected_atoms (list): List of atom names to select (e.g., ["CA"]).
                               If an empty list `[]`, it means select all atoms in the residue.
                               If `None`, it defaults to `["CA"]` selection.

    Returns:
        dict: Mapping of (chain_id, residue_number, atom_name) to Amber 1-based atom index.
        dict (optional): Mapping from input residue index (1-based) to (chain_id, PDB residue number).
    """
    _selected_atoms_internal = ["CA"] if selected_atoms is None else selected_atoms

    atom_indices = {}  # {(chain_id, res_num, atom_name): amber_atom_index}
    residues_in_order = []  # unique (chain_id, res_num) in order of appearance
    amber_atom_index_counter = 1  # AMBER atom indices start at 1

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('structure', pdb_file)

    for model in structure:
        for chain in model:
            chain_id = chain.get_id()
            for residue in chain:
                res_name = residue.get_resname()
                res_num = residue.get_id()[1]
                hetflag = residue.get_id()[0]  # ' ' for standard residues, 'H_' for heteroatoms

                if hetflag == ' ' and res_name in STANDARD_AMINO_ACIDS:
                    for atom in residue:
                        atom_name = atom.get_name()
                        if atom_name in STANDARD_PROTEIN_ATOMS:
                            if (not _selected_atoms_internal or atom_name in _selected_atoms_internal):
                                atom_indices[(chain_id, res_num, atom_name)] = amber_atom_index_counter
                                if (chain_id, res_num) not in residues_in_order:
                                    residues_in_order.append((chain_id, res_num))
                        amber_atom_index_counter += 1

    if not use_pdb_numbers:
        index_to_resnum = {i + 1: residues_in_order[i] for i in range(len(residues_in_order))}
        return atom_indices, index_to_resnum

    return atom_indices, None


def extract_atom_indices(atom_indices_map, index_to_resnum_map, residue_ranges_str, use_pdb_numbers=True):
    """
    Extracts atom indices from specified residue ranges based on the parsing.

    Args:
        atom_indices_map (dict): Mapping of (chain_id, residue_number, atom_name) to atom index.
        index_to_resnum_map (dict or None): Mapping of sequential 1-based residue index to (chain, PDB residue number).
        residue_ranges_str (str): Comma-separated residue ranges (e.g., "1-466,467-932").
                                 These ranges refer to the sequential 1-based residue index if use_pdb_numbers is False.
        use_pdb_numbers (bool): Whether the residue_ranges_str refers to PDB numbering directly.

    Returns:
        list: List of strings, each containing comma-separated atom indices for a residue block.
        list: Flat list of all extracted atom indices (as strings).
    """
    output_block_lines = []
    all_atom_indices_flat = []

    for block_range in residue_ranges_str.split(","):
        start_res, end_res = map(int, block_range.split("-"))

        if use_pdb_numbers:
            unique_res_in_map = sorted(set((c, r) for (c, r, a) in atom_indices_map.keys()),
                                        key=lambda x: (x[0], x[1]))
            selected_residues_tuples = [(chain, res) for (chain, res) in unique_res_in_map
                                         if start_res <= res <= end_res]
        else:
            selected_residues_tuples = [index_to_resnum_map[i] for i in range(start_res, end_res + 1)
                                         if i in index_to_resnum_map]

        block_atom_indices = []
        for (chain, res, atom_name) in atom_indices_map.keys():
            if (chain, res) in selected_residues_tuples:
                block_atom_indices.append(str(atom_indices_map[(chain, res, atom_name)]))

        block_atom_indices = sorted(block_atom_indices, key=int)
        output_block_lines.append(",".join(block_atom_indices))
        all_atom_indices_flat.extend(block_atom_indices)

    return output_block_lines, all_atom_indices_flat


def write_rst_file(output_rst_path, all_atom_indices, rk3_value="RestraintForce", fxyz=(1, 1, 0)):
    """
    Writes an AMBER PMEMD .rst file for individual positional restraints.
    Each atom gets its own &rst block for individual restraint to its reference position.

    Args:
        output_rst_path (str): Path to the output .rst file.
        all_atom_indices (list): List of atom indices (as strings).
        rk3_value (float or str): Restraint force constant (e.g., 0.05 kcal/mol.A^2) or a placeholder.
        fxyz (tuple of 3 ints, each 0 or 1): Which Cartesian axes to restrain (x, y, z).
            Default (1,1,0) restrains x,y only (lateral/membrane-plane restraint);
            use (1,1,1) for full positional restraint, (0,0,1) for z-only, etc.
    """
    if not all_atom_indices:
        raise ValueError(
            f"No atoms selected for {output_rst_path} -- check residue_ranges/selected_atoms/numbering "
            "mode against the actual PDB (pass --allow-empty to write an empty file anyway)."
        )

    fx, fy, fz = fxyz
    with open(output_rst_path, "w") as rst_file:
        for atom_index in all_atom_indices:
            rst_file.write("&rst\n")
            rst_file.write(f"  iat={atom_index},\n")
            rst_file.write("  r1=0.0, r2=0.0,\n")
            rst_file.write("  r3=0.0, r4=0.0,\n")
            rst_file.write(f"  rk2=0.0, rk3={rk3_value},\n")
            rst_file.write(f"  fxyz=({fx},{fy},{fz})\n")
            rst_file.write("&end\n")


def generate_restraint_set(pdb_filename, config, out_dir, placeholder, use_pdb_numbers, allow_empty):
    """Run one restraint-set config entry end-to-end: parse, select, write."""
    name = config.get("name", config["output_file"])
    residue_ranges = config["residue_ranges"]
    selected_atoms = config.get("selected_atoms", [])
    fxyz = tuple(config.get("fxyz", (1, 1, 0)))
    out_path = os.path.join(out_dir, config["output_file"])

    print(f"\n--- Generating {name} ({out_path}) ---")

    atom_indices_map, index_to_resnum_map = parse_pdb(
        pdb_filename, use_pdb_numbers=use_pdb_numbers, selected_atoms=selected_atoms
    )
    _, final_atom_indices = extract_atom_indices(
        atom_indices_map, index_to_resnum_map, residue_ranges, use_pdb_numbers=use_pdb_numbers
    )

    try:
        write_rst_file(out_path, final_atom_indices, rk3_value=placeholder, fxyz=fxyz)
    except ValueError as e:
        if allow_empty:
            print(f"Warning: {e}")
            open(out_path, "w").close()
        else:
            raise

    print(f"AMBER restraint file written to {out_path} with rk3={placeholder}, fxyz={fxyz}")
    print(f"Number of atoms restrained: {len(final_atom_indices)}")


def load_config(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    numbering = cfg.get("numbering", "sequential")
    if numbering not in ("sequential", "pdb"):
        sys.exit(f"Config error: numbering must be 'sequential' or 'pdb', got {numbering!r}")
    return cfg["restraint_sets"], numbering == "pdb"


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pdb", required=True, help="Input PDB structure (e.g. step5_input.pdb).")
    ap.add_argument("--config", help="JSON file defining restraint sets (see "
                                      "restraint_config_example_cav1.2.json). Required unless "
                                      "--all-atoms is used.")
    ap.add_argument("--all-atoms", action="store_true",
                     help="Skip --config: restrain every protein atom, xy-only, one output file. "
                          "Useful as a quick, channel-agnostic default.")
    ap.add_argument("--out-dir", default=".", help="Directory to write .rst files into (default: cwd).")
    ap.add_argument("--placeholder", default="RestraintForce",
                     help="Force-constant placeholder string written as rk3 (default: RestraintForce); "
                          "substituted per-stage later, e.g. by the srun template's sed calls.")
    ap.add_argument("--numbering", choices=["sequential", "pdb"],
                     help="Residue-range numbering mode. Overrides the config file's 'numbering' "
                          "field if given. Default when neither is set: sequential.")
    ap.add_argument("--allow-empty", action="store_true",
                     help="Write an empty .rst file instead of erroring when a restraint set "
                          "selects zero atoms (e.g. a residue range outside this PDB's length).")
    return ap.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.pdb):
        sys.exit(f"No such file: {args.pdb}")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.all_atoms:
        restraint_sets = [{
            "name": "Full Restraint (All Atoms)",
            "output_file": "restraints_xy_all.rst",
            "residue_ranges": None,  # filled in below once we know the protein's extent
            "selected_atoms": [],
            "fxyz": [1, 1, 0],
        }]
        use_pdb_numbers = args.numbering == "pdb"
        # Determine the full sequential residue range directly from the PDB
        _, index_to_resnum_map = parse_pdb(args.pdb, use_pdb_numbers=False, selected_atoms=[])
        n_residues = len(index_to_resnum_map)
        if n_residues == 0:
            sys.exit(f"No protein residues found in {args.pdb}.")
        restraint_sets[0]["residue_ranges"] = f"1-{n_residues}"
        use_pdb_numbers = False  # the synthetic 1-N range above is always sequential
    else:
        if not args.config:
            sys.exit("Either --config or --all-atoms is required.")
        restraint_sets, cfg_use_pdb_numbers = load_config(args.config)
        use_pdb_numbers = cfg_use_pdb_numbers if args.numbering is None else (args.numbering == "pdb")

    print(f"Parsing PDB file: {args.pdb}")
    for config in restraint_sets:
        generate_restraint_set(
            args.pdb, config, args.out_dir, args.placeholder, use_pdb_numbers, args.allow_empty
        )

    print("\nAll restraint files generated successfully!")


if __name__ == "__main__":
    main()
