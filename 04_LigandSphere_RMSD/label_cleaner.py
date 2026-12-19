#!/usr/bin/env python3
import os
import sys
import re
import datetime
from pathlib import Path

PREFIXES = ["aligned"]   # add more if needed

# Matches this script's own output format, e.g. "rel_E1135K_R1_S23" or
# "WT_R1". Mutation tokens (E1135K, WT, ...) never contain underscores, so
# this cannot false-positive on raw AlphaFold filenames like
# "E1135K_rank_001_model_4_cut", which have trailing segments that don't fit.
CLEAN_PATTERN = re.compile(r"^(rel_)?[A-Za-z0-9]+(_R\d+)?(_S\d+)?$")


def is_already_clean(base):
    """True if `base` (filename, with or without .pdb) is already in this
    script's output format. Re-running clean_label() on such a name would
    misparse it (e.g. "rel_E1135K_R1_S23" -> mutation "rel", losing the
    mutation id), so these must be left untouched.
    """
    stem = base[:-4] if base.lower().endswith(".pdb") else base
    return bool(CLEAN_PATTERN.match(stem))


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

def clean_label(filename):
    """
    Examples:

    aligned_E1135K_relaxed_rank_001_seed_023.pdb
      → rel_E1135K_R1_S23

    E1135K_rank_001_model_4_cut.pdb
      → E1135K_R1
    """

    base = os.path.basename(filename)

    if not base.lower().endswith(".pdb"):
        return None

    name = base[:-4]  # strip .pdb
    parts = name.split("_")

    # remove known prefixes
    while parts and parts[0] in PREFIXES:
        parts.pop(0)

    if not parts:
        return None

    mutation = parts[0]

    relaxed = False
    rank = None
    seed = None

    i = 0
    while i < len(parts):
        p = parts[i]

        if p == "relaxed":
            relaxed = True

        # rank_001 or rank 001 or rank001
        if p == "rank":
            if i + 1 < len(parts) and parts[i + 1].isdigit():
                rank = int(parts[i + 1])
                i += 1
        else:
            m = re.match(r"rank(\d+)", p)
            if m:
                rank = int(m.group(1))

        # seed_023 or seed 023 or seed023
        if p == "seed":
            if i + 1 < len(parts) and parts[i + 1].isdigit():
                seed = int(parts[i + 1])
                i += 1
        else:
            m = re.match(r"seed(\d+)", p)
            if m:
                seed = int(m.group(1))

        i += 1

    label = ""
    if relaxed:
        label += "rel_"

    label += mutation

    if rank is not None:
        label += f"_R{rank}"

    if seed is not None:
        label += f"_S{seed}"

    return label


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 label_cleaner.py *.pdb")
        sys.exit(1)

    inputs = [f for f in sys.argv[1:] if f.lower().endswith(".pdb")]
    renamed = []
    unchanged = []
    skipped = []

    for f in sys.argv[1:]:
        if not f.lower().endswith(".pdb"):
            continue

        if is_already_clean(os.path.basename(f)):
            print(f"{f} → (already clean, no change)")
            unchanged.append(f)
            continue

        new_label = clean_label(f)
        if new_label is None:
            continue

        new_name = new_label + ".pdb"

        if os.path.basename(f) == new_name:
            print(f"{f} → (no change)")
            unchanged.append(f)
            continue

        if os.path.exists(new_name):
            print(f"SKIP (exists): {new_name}")
            skipped.append((f, new_name))
            continue

        print(f"{f} → {new_name}")
        os.rename(f, new_name)
        renamed.append((f, new_name))

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    notes_parts = []
    if renamed:
        notes_parts.append("renamed: " + "; ".join(f"{o}->{n}" for o, n in renamed))
    if unchanged:
        notes_parts.append(f"{len(unchanged)} already clean")
    if skipped:
        notes_parts.append(f"{len(skipped)} skipped (target name already existed)")

    _append_log(
        cwd=".",
        script="label_cleaner.py",
        command=command,
        inputs=inputs,
        outputs=[n for _, n in renamed] or ["(no renames performed)"],
        notes="; ".join(notes_parts) if notes_parts else None,
    )