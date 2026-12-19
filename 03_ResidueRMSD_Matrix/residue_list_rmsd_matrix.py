#!/usr/bin/env python3
"""
Unified RMSD matrix script
Edit residue_selection before starting
Modes:
  --mode ca | backbone | sidechain
"""
# Example Usage
# CA RMSD
# python3 rmsd_matrix.py --mode ca --out_csv ca.csv --out_png ca.png

# Backbone RMSD
# python3 rmsd_matrix.py --mode backbone --out_csv bb.csv --out_png bb.png

# Sidechain RMSD 
# python3 rmsd_matrix.py --mode sidechain --out_csv sc.csv --out_png sc.png
""""""

import os
import re
import sys
import csv
import datetime
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser


def _ligand_log_path(cwd="."):
    """Resolve the per-ligand log file: <LigandDir>/<LigandDir>.log.
    If cwd is a Relaxed/Nonrelaxed subdirectory, log to the directory above it
    so all runs touching one ligand accumulate in a single file.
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


def save_labeled_csv(matrix, labels, out_csv):
    """Write the matrix with model names as the header row and first column,
    so the CSV is self-describing without cross-referencing the PNG."""
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([""] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + [f"{v:.4f}" for v in row])


def _display_labels(names):
    """Short heatmap tick labels for a list of model filenames: drop the seed
    suffix and extension, the 'rel_' prefix, and a trailing '_R1' (rank 1 is
    implied), e.g. 'rel_E1135K_R1_S23.pdb' -> 'E1135K'. Other ranks keep
    their suffix ('E1135K_R2'). If that makes two models in the same matrix
    collide within a single-group matrix, 'rel_' is put back on the relaxed
    ones. In combined Relaxed+Nonrelaxed matrices the group is shown by the
    quadrant labels/lines instead, so no prefix is kept.
    Display-only: the CSV keeps full filenames.
    """
    parts = []
    for n in names:
        s = re.sub(r"(_R\d+).*$", r"\1", n)       # drop seed suffix + extension
        if s == n and s.lower().endswith(".pdb"):
            s = s[:-4]
        relaxed = s.startswith("rel_")
        if relaxed:
            s = s[len("rel_"):]
        s = re.sub(r"_R1$", "", s)
        parts.append((s, relaxed))
    out = [s for s, _ in parts]
    n_rel = sum(r for _, r in parts)
    mixed = 0 < n_rel < len(parts)   # combined matrix: quadrants show the group
    if not mixed and len(set(out)) != len(out):
        out = [("rel_" + s) if relaxed else s for s, relaxed in parts]
    return out


# Colormap and colorbar label per mode. All modes use the same blue-to-red
# colormap, matching the GlobalMatrix heatmaps.
_MODE_STYLE = {
    "ca": ("coolwarm", "Cα RMSD (Å)"),
    "backbone": ("coolwarm", "Backbone RMSD (Å)"),
    "sidechain": ("coolwarm", "Sidechain RMSD (Å)"),
}


def _read_peer_matrix_values(peer_csvs):
    """Read numeric values out of one or more peer labeled matrix CSVs
    (skipping each one's header row and label column), for folding into a
    shared color scale. Accepts a single path, a list of paths, or None/[].
    """
    if not peer_csvs:
        return []
    if isinstance(peer_csvs, (str, Path)):
        peer_csvs = [peer_csvs]
    values = []
    for peer_csv in peer_csvs:
        p = Path(peer_csv)
        if not p.exists() or p.stat().st_size == 0:
            continue
        with open(p, newline="") as fh:
            rows = list(csv.reader(fh))
        for row in rows[1:]:
            for cell in row[1:]:
                try:
                    values.append(float(cell))
                except ValueError:
                    pass
    return values


# USER-EDITABLE RESIDUE LIST

RESIDUE_SELECTION = [("A",1042), ("A",1045), ("A",1046), ("A",1047), ("A",1048), ("A",1049), ("A",1050), ("A",1051), ("A",1052), ("A",1053), ("A",1054), ("A",1055), ("A",1056), ("A",1057), ("A",1058), ("A",1059), ("A",1060), ("A",1061), ("A",1063), ("A","1125-1126"), ("A","1127-1128"), ("A",1129), ("A",1130), ("A",1131), ("A",1132), ("A","1133-1134"), ("A","1169-1170"), ("A","1171-1172"), ("A",1173), ("A",1174), ("A",1175), ("A",1176), ("A","1177-1178"), ("A",1179), ("A",1180), ("A",1181), ("A","1182-1185"), ("A",1461), ("A",1463), ("A",1502), ("A",1504), ("A","1505-1507"), ("A","1508-1510"), ("A",1511), ("A","1512-1513"), ("A","1514-1517")]
# Example:
# RESIDUE_SELECTION = {("A", 401), ("A", 402), ("A", "410-414")} # make sure to use " " for ranges

BACKBONE = {"N", "CA", "C", "O"}


def residue_allowed(chain, resnum):
    if RESIDUE_SELECTION is None:
        return True

    for entry in RESIDUE_SELECTION:

        # Case 1: (chain, resnum)
        if isinstance(entry, tuple):
            c, val = entry
            if c != chain:
                continue

            if isinstance(val, int):
                if resnum == val:
                    return True

            elif isinstance(val, str) and "-" in val:
                start, end = map(int, val.split("-"))
                if start <= resnum <= end:
                    return True

        # Case 2: chain-agnostic
        else:
            if isinstance(entry, int):
                if resnum == entry:
                    return True

            elif isinstance(entry, str) and "-" in entry:
                start, end = map(int, entry.split("-"))
                if start <= resnum <= end:
                    return True

    return False
    
def load_atom_map(pdb_path, mode):
    """
    Returns:
      dict[(chain, resnum)] -> dict[atom_name] = coord
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("m", pdb_path)

    atom_map = {}

    for model in structure:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue

                resnum = res.id[1]
                if not residue_allowed(chain.id, resnum):
                    continue

                atoms = {}
                for atom in res:
                    name = atom.get_name()

                    if name.startswith("H"):
                        continue

                    if mode == "ca":
                        if name != "CA":
                            continue
                    elif mode == "backbone":
                        if name not in BACKBONE:
                            continue
                    elif mode == "sidechain":
                        if name in BACKBONE:
                            continue

                    atoms[name] = atom.coord

                if atoms:
                    atom_map[(chain.id, resnum)] = atoms

    return atom_map


def build_template(all_maps):
    """Intersection of (residue, atom) across all models"""
    common_res = set(all_maps[0].keys())
    for m in all_maps[1:]:
        common_res &= set(m.keys())

    template = []
    for key in sorted(common_res):
        atom_sets = [set(m[key].keys()) for m in all_maps]
        common_atoms = set.intersection(*atom_sets)
        for atom in sorted(common_atoms):
            template.append((key, atom))

    return template


def build_arrays(all_maps, template):
    arrays = []
    for m in all_maps:
        coords = [m[key][atom] for key, atom in template]
        arrays.append(np.asarray(coords))
    return arrays


def kabsch_rmsd(X, Y):
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)

    C = Xc.T @ Yc
    V, _, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    U = V @ np.diag([1, 1, d]) @ Wt

    diff = (Xc @ U) - Yc
    return np.sqrt((diff ** 2).sum() / X.shape[0])


def pairwise_rmsd(arrays):
    n = len(arrays)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            mat[i, j] = mat[j, i] = kabsch_rmsd(arrays[i], arrays[j])
    return mat


def _decorate_groups(fig, ax, raw_labels):
    """For a combined Relaxed+Nonrelaxed matrix (Nonrelaxed block first, then
    Relaxed), draw black lines splitting it into quadrants and bold group
    labels along the left and bottom edges. No-op for single-group matrices."""
    if not raw_labels:
        return
    rel = [os.path.basename(l).startswith("rel_") for l in raw_labels]
    n, n_rel = len(rel), sum(rel)
    n_non = n - n_rel
    if n_rel == 0 or n_non == 0 or rel != [False] * n_non + [True] * n_rel:
        return
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    b = n_non - 0.5
    ax.axhline(b, color="black", lw=2)
    ax.axvline(b, color="black", lw=2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    x0 = min(inv.transform((t.get_window_extent(rend).x0, 0))[0] for t in ax.get_yticklabels())
    y0 = min(inv.transform((0, t.get_window_extent(rend).y0))[1] for t in ax.get_xticklabels())
    for name, (lo, hi) in (("Nonrelaxed", (-0.5, b)), ("Relaxed", (b, n - 0.5))):
        mid = (lo + hi) / 2
        ax.text(x0 - 0.03, mid, name, transform=ax.get_yaxis_transform(),
                rotation=90, ha="right", va="center", fontsize=12, fontweight="bold")
        ax.text(mid, y0 - 0.03, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=12, fontweight="bold")


def save_heatmap(mat, labels, out_png, mode, vmin=None, vmax=None, raw_labels=None):
    cmap, cbar_label = _MODE_STYLE.get(mode, ("plasma", f"{mode.upper()} RMSD (Å)"))
    plt.figure(figsize=(10, 8))
    im = plt.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im, label=cbar_label)
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    _decorate_groups(plt.gcf(), plt.gca(), raw_labels)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--mode", choices=["ca", "backbone", "sidechain"], required=True)
    ap.add_argument("--out_csv", default="rmsd.csv")
    ap.add_argument("--out_png", default="rmsd.png")
    ap.add_argument("--peer_csv", type=str, action="append", default=None, help="A sibling run's own labeled output CSV (e.g. the Nonrelaxed matrix when this is Relaxed) whose values should be folded into the heatmap color scale, so the heatmaps are directly comparable. Repeat this flag to fold in more than one peer (e.g. both Nonrelaxed and the combined matrix).")
    args = ap.parse_args()

    pdbs = sorted((f for f in os.listdir(args.dir) if f.endswith(".pdb")), key=lambda f: (f.startswith("rel_"), f))
    print(f"Found {len(pdbs)} PDBs")

    maps = []
    labels = []

    for pdb in pdbs:
        m = load_atom_map(os.path.join(args.dir, pdb), args.mode)
        if not m:
            print(f"WARNING: {pdb} skipped (no usable atoms)")
            continue
        maps.append(m)
        labels.append(pdb)

    print(f"Loaded {len(maps)} models")

    template = build_template(maps)
    if not template:
        raise RuntimeError("No common atoms after filtering")

    residues = sorted({key for key, _ in template})
    print(f"Residues used: {len(residues)}")
    print(f"Total atoms used: {len(template)}")

    arrays = build_arrays(maps, template)
    rmsd_mat = pairwise_rmsd(arrays)

    save_labeled_csv(rmsd_mat, labels, args.out_csv)
    print(f"Saved CSV → {args.out_csv}")

    peer_values = _read_peer_matrix_values(args.peer_csv)
    all_values = rmsd_mat.flatten().tolist() + peer_values
    vmin = min(all_values) if all_values else None
    vmax = max(all_values) if all_values else None
    display_labels = _display_labels(labels)
    save_heatmap(rmsd_mat, display_labels, args.out_png, args.mode, vmin=vmin, vmax=vmax, raw_labels=labels)
    print(f"Saved PNG → {args.out_png}")

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=args.dir,
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[os.path.join(args.dir, p) for p in pdbs],
        outputs=[args.out_csv, args.out_png],
        notes=f"mode={args.mode}; models={len(labels)}; residues={len(residues)}; atoms={len(template)}; peer_csv={args.peer_csv}",
    )


if __name__ == "__main__":
    main()
