#!/usr/bin/env python3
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
    """Resolve the per-stage log file: <StageDir>/<StageDir>.log.
    If cwd is a Relaxed/Nonrelaxed subdirectory, log to the directory above it
    so all runs touching one stage accumulate in a single file.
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


def save_labeled_csv(matrix, labels, out_csv):
    """Write the matrix with model names as the header row and first column,
    so the CSV is self-describing without cross-referencing the PNG."""
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([""] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + [f"{v:.3f}" for v in row])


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


def _read_peer_matrix_values(peer_csv):
    """Read numeric values out of a peer's labeled matrix CSV (skipping the
    header row and label column), for folding into a shared color scale."""
    if not peer_csv:
        return []
    p = Path(peer_csv)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with open(p, newline="") as fh:
        rows = list(csv.reader(fh))
    values = []
    for row in rows[1:]:
        for cell in row[1:]:
            try:
                values.append(float(cell))
            except ValueError:
                pass
    return values


def load_ca_atoms(pdb_path):
    """Return a dict of (chain_id, res_id) -> CA coordinates"""
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("model", pdb_path)
    except Exception:
        return None

    ca_atoms = {}
    for model in structure:
        for chain in model:
            for res in chain:
                if "CA" in res:
                    key = (chain.id, res.id)
                    ca_atoms[key] = res["CA"].coord
    return ca_atoms if ca_atoms else None


def compute_rmsd(X, Y):
    """Kabsch RMSD: X and Y are Nx3 numpy arrays"""
    if X.shape != Y.shape:
        raise ValueError("Coordinate arrays must have same shape")
    # center coordinates
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)

    C = np.dot(Xc.T, Yc)
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(np.dot(V, Wt)))
    U = np.dot(np.dot(V, np.diag([1, 1, d])), Wt)

    X_rot = np.dot(Xc, U)
    diff = X_rot - Yc
    rmsd = np.sqrt(np.sum(diff**2) / X.shape[0])
    return rmsd


def pairwise_rmsd(models):
    n = len(models)
    mtx = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            rms = compute_rmsd(models[i], models[j])
            mtx[i, j] = mtx[j, i] = rms
    return mtx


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


def save_heatmap(matrix, labels, out_png, vmin=None, vmax=None, raw_labels=None):
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, cmap="coolwarm", interpolation="nearest", vmin=vmin, vmax=vmax)
    plt.colorbar(label="Cα RMSD (Å)")
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    _decorate_groups(plt.gcf(), plt.gca(), raw_labels)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="Directory containing PDB files")
    ap.add_argument("--out_csv", default="rmsd_ca.csv")
    ap.add_argument("--out_png", default="rmsd_ca.png")
    ap.add_argument("--peer_csv", type=str, default=None, help="A sibling run's own labeled output CSV (e.g. the Nonrelaxed matrix when this is Relaxed) whose values should be folded into the heatmap color scale, so both heatmaps are directly comparable")
    args = ap.parse_args()

    pdbs = sorted([f for f in os.listdir(args.dir) if f.lower().endswith(".pdb")], key=lambda f: (f.startswith("rel_"), f))
    print(f"Found {len(pdbs)} PDBs")

    # Load CA atoms for all models
    all_atoms = []
    labels = []
    for pdb in pdbs:
        atoms = load_ca_atoms(os.path.join(args.dir, pdb))
        if not atoms:
            print(f"WARNING: {pdb} missing CA atoms → skipped.")
            continue
        all_atoms.append(atoms)
        labels.append(pdb)

    print(f"Loaded {len(all_atoms)} models.")

    if len(all_atoms) < 2:
        print("Not enough models to compute RMSD.")
        return

    # Find intersection of residues across all models
    common_keys = set(all_atoms[0].keys())
    for atoms in all_atoms[1:]:
        common_keys &= set(atoms.keys())
    common_keys = sorted(common_keys)
    print(f"Using {len(common_keys)} common residues for RMSD.")

    if len(common_keys) == 0:
        print("No common residues found!")
        return

    # Build aligned numpy arrays for each model
    aligned_models = []
    for atoms in all_atoms:
        coords = np.array([atoms[key] for key in common_keys])
        aligned_models.append(coords)

    print("Computing RMSD matrix...")
    rmsd_mat = pairwise_rmsd(aligned_models)

    # Save CSV (labeled: model names as header row + first column)
    save_labeled_csv(rmsd_mat, labels, args.out_csv)
    print(f"Saved CSV → {args.out_csv}")

    # Save heatmap, folding the peer run's values into the color scale if given
    peer_values = _read_peer_matrix_values(args.peer_csv)
    all_values = rmsd_mat.flatten().tolist() + peer_values
    vmin = min(all_values) if all_values else None
    vmax = max(all_values) if all_values else None
    display_labels = _display_labels(labels)
    save_heatmap(rmsd_mat, display_labels, args.out_png, vmin=vmin, vmax=vmax, raw_labels=labels)
    print(f"Saved PNG → {args.out_png}")

    interpreter = os.path.basename(sys.executable) or "python3"
    command = interpreter + " " + " ".join(sys.argv)
    _append_log(
        cwd=args.dir,
        script=os.path.basename(sys.argv[0]),
        command=command,
        inputs=[os.path.join(args.dir, p) for p in pdbs],
        outputs=[args.out_csv, args.out_png],
        notes=f"models={len(labels)}; common_residues={len(common_keys)}; peer_csv={args.peer_csv}",
    )


if __name__ == "__main__":
    main()