#!/usr/bin/env python3
"""
hole2_naming.py

HOLE2 works best with short, fixed-length identifiers rather than the long
descriptive PDB names used elsewhere in this pipeline (HOLE's Fortran-derived
I/O and fixed-width .sph/.log parsing get unreliable with long file/path
names). This module derives a compact 4-character code for each model:

    <residue letter><location digit><rank digit><U|R>

  - residue letter: the one-letter wild-type amino acid being mutated (e.g.
    "E" for E1135K). WT models are the one exception: they use "WT" + rank +
    U/R instead of a single letter + location digit (there's no mutated
    residue to draw a digit from).
  - location digit: normally the FIRST digit of the mutated residue number
    (e.g. "1135" -> "1"). If two or more mutations in the same batch share
    both the same residue letter AND the same first digit (e.g. G402S and
    G406R both start "G4..."), all of them switch to using the LAST digit of
    the residue number instead (402 -> "2", 406 -> "6"), so they stay
    distinct. This fallback is computed per batch (per directory/run), not
    globally -- the same mutation can get a different location digit in a
    batch that includes its collision partner vs one that doesn't.
  - rank digit: the docking rank (1, 2, 3, ...).
  - U|R: "U" for Nonrelaxed (unrelaxed), "R" for Relaxed.

Examples (from the E1135K/G402S/G406R mutation set):
    E1135K_rank_001_model_4_cut.pdb (Nonrelaxed, rank 1)     -> E11U
    E1135K_rank_002_model_4_cut.pdb (Nonrelaxed, rank 2)     -> E12U
    E1135K_relaxed_rank_001_seed_023.pdb (Relaxed, rank 1)   -> E11R
    G402S_rank_001_model_4_cut.pdb (Nonrelaxed, rank 1)      -> G21U  (last-digit fallback: collides with G406R on "G4..")
    G406R_rank_001_model_4_cut.pdb (Nonrelaxed, rank 1)      -> G61U
    WT_rank_001_model_4_cut.pdb (Nonrelaxed, rank 1)         -> WT1U

This module works on this pipeline's already-label-cleaned filenames (see
../1_LigandSphere/*/label_cleaner.py), i.e.:
    Relaxed:    rel_<mutation>_R<rank>_S<seed>.pdb
    Nonrelaxed: <mutation>_R<rank>.pdb
"""

import re
from collections import defaultdict


MUTATION_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
CLEANED_STEM_RE = re.compile(r"^(.+)_R(\d+)(?:_S\d+)?$")


def parse_model_name(pdb_name):
    """
    Parse an already-label-cleaned PDB filename (or bare stem) into
    (mutation, rank, group).

    Accepts both the "rel_<mutation>_R<rank>_S<seed>" (Relaxed) and
    "<mutation>_R<rank>" (Nonrelaxed) formats label_cleaner.py produces.

    Returns (mutation: str, rank: int, group: "Relaxed"|"Nonrelaxed"), or
    None if the name doesn't match either format (e.g. a reference
    structure like "8hmb").
    """
    stem = pdb_name[:-4] if pdb_name.lower().endswith(".pdb") else pdb_name

    if stem.startswith("rel_"):
        group = "Relaxed"
        stem = stem[len("rel_"):]
    else:
        group = "Nonrelaxed"

    m = CLEANED_STEM_RE.match(stem)
    if not m:
        return None
    mutation, rank = m.group(1), int(m.group(2))
    return mutation, rank, group


def _location_digits(mutations):
    """
    Given an iterable of mutation names (e.g. ["E1135K", "G402S", "G406R"]),
    return {mutation: location_digit} following the collision rule: default
    to the first digit of the residue number, but fall back to the last
    digit for every mutation that shares both its residue letter and first
    digit with at least one other mutation in the batch.
    """
    parsed = {}
    for mut in set(mutations):
        if mut == "WT":
            continue
        m = MUTATION_RE.match(mut)
        if not m:
            raise ValueError(
                f"Unrecognized mutation name format: {mut!r} "
                f"(expected e.g. 'E1135K': one letter, digits, one letter)"
            )
        wt_aa, resnum, _mut_aa = m.groups()
        parsed[mut] = (wt_aa, resnum)

    # Group by (residue letter, first digit) to find collisions.
    groups = defaultdict(list)
    for mut, (wt_aa, resnum) in parsed.items():
        groups[(wt_aa.upper(), resnum[0])].append(mut)

    digits = {}
    for mut, (wt_aa, resnum) in parsed.items():
        collision = len(groups[(wt_aa.upper(), resnum[0])]) > 1
        digits[mut] = resnum[-1] if collision else resnum[0]
    return digits


def build_codes(models):
    """
    models: iterable of (mutation, rank, group) tuples, e.g. from
    parse_model_name().

    Returns {(mutation, rank, group): code} with 4-character codes, unique
    within this batch. Raises ValueError on an unresolved collision (should
    not happen for a well-formed mutation set, but this is checked
    defensively -- HOLE silently overwriting one run's output with
    another's would be a much worse failure mode than erroring here).
    """
    models = list(models)
    mutations = [mut for mut, _rank, _group in models if mut != "WT"]
    loc_digits = _location_digits(mutations)

    codes = {}
    seen = {}
    for mut, rank, group in models:
        suffix = "R" if group == "Relaxed" else "U"
        if mut == "WT":
            code = f"WT{rank}{suffix}"
        else:
            code = f"{mut[0].upper()}{loc_digits[mut]}{rank}{suffix}"

        key = (mut, rank, group)
        if code in seen and seen[code] != key:
            raise ValueError(
                f"4-digit code collision: {code!r} generated for both "
                f"{seen[code]!r} and {key!r}. Codes must be unique within a "
                f"batch -- check the mutation set for an unhandled naming "
                f"clash and extend the collision rule if needed."
            )
        seen[code] = key
        codes[key] = code
    return codes


def build_codes_from_filenames(filenames):
    """
    Convenience wrapper: given an iterable of PDB filenames, parse each with
    parse_model_name() (silently skipping ones that don't match, e.g.
    reference structures) and return {filename: code}.
    """
    parsed = {}
    for name in filenames:
        result = parse_model_name(name)
        if result is not None:
            parsed[name] = result

    codes_by_key = build_codes(parsed.values())
    return {name: codes_by_key[key] for name, key in parsed.items()}


if __name__ == "__main__":
    # Self-check against the worked examples from the mutation set this
    # pipeline was built around. Run directly (`python3 hole2_naming.py`) to
    # verify the derivation rule after any changes to this module.
    examples = {
        "E1135K_rank_001_model_4_cut.pdb": "E11U",
        "E1135K_rank_002_model_4_cut.pdb": "E12U",
        "E1135K_relaxed_rank_001_seed_023.pdb": "E11R",
        "G402S_rank_001_model_4_cut.pdb": "G21U",
        "G402S_rank_002_model_4_cut.pdb": "G22U",
        "G402S_relaxed_rank_001_seed_023.pdb": "G21R",
        "G402S_relaxed_rank_002_seed_024.pdb": "G22R",
        "G406R_rank_001_model_4_cut.pdb": "G61U",
        "G406R_rank_002_model_4_cut.pdb": "G62U",
        "G406R_relaxed_rank_001_seed_025.pdb": "G61R",
        "G406R_relaxed_rank_002_seed_023.pdb": "G62R",
    }

    # These examples use raw (not yet label-cleaned) AlphaFold-style names,
    # so clean them first exactly as label_cleaner.py would.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1_LigandSphere" / "Benidipine"))
    from label_cleaner import clean_label

    cleaned = {clean_label(raw) + ".pdb": expected for raw, expected in examples.items()}
    codes = build_codes_from_filenames(cleaned.keys())

    failures = []
    for name, expected in cleaned.items():
        actual = codes.get(name)
        status = "OK" if actual == expected else "MISMATCH"
        if actual != expected:
            failures.append((name, expected, actual))
        print(f"{status:8} {name:45} expected={expected} actual={actual}")

    if failures:
        print(f"\n{len(failures)} mismatch(es).")
        sys.exit(1)
    print(f"\nAll {len(cleaned)} examples matched.")
