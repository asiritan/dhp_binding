#!/usr/bin/env python3
"""
build_hole2_pdbs.py

Stage a pdbs/ directory for run_all_hole2.sh: reads the already
label-cleaned PDBs from a Relaxed and a Nonrelaxed directory (see
../1_LigandSphere/*/label_cleaner.py), computes a compact 4-character HOLE2
code for each (see hole2_naming.py), and copies each PDB into --out_dir
renamed to "<code>.pdb". Also writes hole2_code_mapping.csv there so every
code can always be traced back to its original filename.

Usage:
    python3 build_hole2_pdbs.py --relaxed_dir ../2_GlobalMatrix/Relaxed \\
        --nonrelaxed_dir ../2_GlobalMatrix/Nonrelaxed --out_dir pdbs
"""

import csv
import datetime
import os
import shutil
import sys
import argparse
from pathlib import Path

from hole2_naming import parse_model_name, build_codes


def _ligand_log_path(cwd="."):
    """Resolve the per-stage log file: <StageDir>/<StageDir>.log.
    If cwd is a Relaxed/Nonrelaxed/Combined subdirectory, log to the
    directory above it so all runs touching one stage accumulate in one
    file.
    """
    d = Path(cwd).resolve()
    if d.name in ("Relaxed", "Nonrelaxed", "Combined"):
        stage_dir = d.parent
    else:
        stage_dir = d
    return stage_dir / f"{stage_dir.name}.log"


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


def main():
    ap = argparse.ArgumentParser(description="Stage 4-digit-coded PDBs for HOLE2")
    ap.add_argument("--relaxed_dir", required=True, help="Directory of label-cleaned Relaxed PDBs")
    ap.add_argument("--nonrelaxed_dir", required=True, help="Directory of label-cleaned Nonrelaxed PDBs")
    ap.add_argument("--out_dir", default="pdbs", help="Directory to stage renamed PDBs into (default: pdbs)")
    args = ap.parse_args()

    relaxed_dir = Path(args.relaxed_dir)
    nonrelaxed_dir = Path(args.nonrelaxed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect (source_path, mutation, rank, group), skipping anything that
    # doesn't match this pipeline's label-cleaned naming (e.g. a stray
    # reference structure that isn't a mutant/WT model).
    entries = []
    skipped = []
    for src_dir in (relaxed_dir, nonrelaxed_dir):
        if not src_dir.is_dir():
            continue
        for pdb in sorted(src_dir.glob("*.pdb")):
            parsed = parse_model_name(pdb.name)
            if parsed is None:
                skipped.append(str(pdb))
                continue
            mutation, rank, group = parsed
            entries.append((pdb, mutation, rank, group))

    if not entries:
        print("ERROR: no label-cleaned PDBs found in either directory -- nothing to stage.", file=sys.stderr)
        sys.exit(1)

    codes = build_codes([(mutation, rank, group) for _p, mutation, rank, group in entries])

    # Fresh build each run: clear stale codes and the previous mapping, so
    # this dir never drifts from the current Relaxed/Nonrelaxed contents.
    for old in out_dir.glob("*.pdb"):
        old.unlink()
    mapping_csv = out_dir / "hole2_code_mapping.csv"

    rows = []
    for pdb, mutation, rank, group in entries:
        code = codes[(mutation, rank, group)]
        dest = out_dir / f"{code}.pdb"
        shutil.copy2(pdb, dest)
        rows.append({
            "code": code,
            "original_filename": pdb.name,
            "mutation": mutation,
            "rank": rank,
            "group": group,
            "source_path": str(pdb),
        })

    rows.sort(key=lambda r: r["code"])
    with open(mapping_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["code", "original_filename", "mutation", "rank", "group", "source_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Staged {len(rows)} PDBs into {out_dir} (codes: {', '.join(r['code'] for r in rows)})")
    print(f"Mapping written to {mapping_csv}")
    if skipped:
        print(f"Skipped {len(skipped)} file(s) that didn't match the expected naming: {skipped}")

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=".",
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[str(relaxed_dir), str(nonrelaxed_dir)],
        outputs=[str(out_dir / f"{r['code']}.pdb") for r in rows] + [str(mapping_csv)],
        notes=f"staged={len(rows)}; skipped={len(skipped)}",
    )


if __name__ == "__main__":
    main()
