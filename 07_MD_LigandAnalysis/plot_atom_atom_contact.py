"""
Ligand atom × protein atom contact scatter.
Each point = one contact event (frame where distance < cutoff).
Color = time. Only atom pairs that ever contact are shown.

More granular than plot_atom_residue_contact.py — expands each residue
into its individual heavy atoms so you can see exactly which atoms interact.

Standalone: python plot_atom_atom_contact.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from MDAnalysis.analysis import distances

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain, _guess_element, elem_color


def analyze(u, ligand, protein, contact_resids, times, stride, cutoff=5.0):
    """
    For every frame, find all (ligand heavy atom, protein heavy atom) pairs
    within cutoff. Returns sparse event arrays for plotting.
    """
    lig_heavy  = ligand.select_atoms("not name H*")
    prot_heavy = protein.select_atoms(
        "not name H* and resid " + " ".join(str(r) for r in contact_resids)
    )

    lig_names  = np.array([a.name for a in lig_heavy])
    prot_names = np.array([f"{a.resname}{a.resid}-{a.name}" for a in prot_heavy])
    prot_resids= np.array([a.resid for a in prot_heavy])

    evt_times, evt_lig, evt_prot = [], [], []

    for fi, _ in enumerate(u.trajectory[::stride]):
        d = distances.distance_array(
            lig_heavy.positions, prot_heavy.positions, box=u.dimensions
        )
        lig_ai, prot_ai = np.where(d < cutoff)
        t = times[fi]
        for la, pa in zip(lig_ai, prot_ai):
            evt_times.append(t)
            evt_lig.append(la)
            evt_prot.append(pa)

    return {
        "times":       np.array(evt_times, dtype=float),
        "lig_idxs":    np.array(evt_lig,   dtype=int),
        "prot_idxs":   np.array(evt_prot,  dtype=int),
        "lig_names":   lig_names,
        "prot_names":  prot_names,
        "prot_resids": prot_resids,
        "lig_heavy":   lig_heavy,
    }


def plot(data, contact_resids, protein, output_prefix="md_analysis", cutoff=5.0):
    t_evt      = data["times"]
    l_idx      = data["lig_idxs"]
    p_idx      = data["prot_idxs"]
    lig_names  = data["lig_names"]
    prot_names = data["prot_names"]
    prot_resids= data["prot_resids"]
    lig_heavy  = data["lig_heavy"]

    if len(t_evt) == 0:
        print("  No atom-atom contact events found — try increasing --cutoff.")
        return

    # Keep only protein atoms that actually had a contact
    active_prot = np.unique(p_idx)
    # Re-index protein axis to only active atoms
    prot_remap  = {old: new for new, old in enumerate(active_prot)}
    p_idx_r     = np.array([prot_remap[p] for p in p_idx])

    active_prot_names  = prot_names[active_prot]
    active_prot_resids = prot_resids[active_prot]

    n_lig  = len(lig_names)
    n_prot = len(active_prot)

    # Figure sizing
    fig_w = max(12, n_lig  * 0.45 + 3)
    fig_h = max(8,  n_prot * 0.22 + 3)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = cm.viridis
    norm = Normalize(vmin=t_evt.min(), vmax=t_evt.max())
    sc = ax.scatter(l_idx, p_idx_r, c=t_evt, cmap=cmap, norm=norm,
                    s=6, alpha=0.35, linewidths=0)

    # X axis — ligand atom names, colored by element
    ax.set_xticks(range(n_lig))
    # Tick labels stay smaller than the shared base size deliberately: this
    # axis can carry many ligand/protein atom names at once.
    ax.set_xticklabels(lig_names, rotation=45, ha="right", fontsize=8)
    for tick, atom in zip(ax.get_xticklabels(), lig_heavy):
        tick.set_color(elem_color(_guess_element(atom)))

    # Y axis — protein atom labels (RESNAME+RESID-ATOMNAME), colored by domain
    ax.set_yticks(range(n_prot))
    ax.set_yticklabels(active_prot_names, fontsize=8)
    for tick, resid in zip(ax.get_yticklabels(), active_prot_resids):
        tick.set_color(VSD_COLORS[assign_domain(resid)])

    ax.set_xlabel("Ligand heavy atom")
    ax.set_ylabel("Protein atom (residue-atom)")
    ax.set_title(f"Ligand Atom–Protein Atom Contacts over Time (cutoff {cutoff} Å)")
    ax.set_xlim(-0.5, n_lig - 0.5)
    ax.set_ylim(-0.5, n_prot - 0.5)
    ax.grid(linewidth=0.3, alpha=0.4)

    # Colorbar — rightmost outside
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Time (ns)")

    # Domain legend for y-axis
    domain_patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
                      for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    domain_leg = ax.legend(handles=domain_patches, title="Domain (y-label)",
                           loc="upper left",
                           bbox_to_anchor=(1.08, 1), borderaxespad=0, framealpha=0.9)
    ax.add_artist(domain_leg)

    # Element legend for x-axis
    seen_elems = {}
    for atom in lig_heavy:
        el = _guess_element(atom)
        if el not in seen_elems:
            seen_elems[el] = elem_color(el)
    elem_patches = [mpatches.Patch(color=c, label=el) for el, c in seen_elems.items()]
    ax.legend(handles=elem_patches, title="Element (x-label)",
              loc="upper left",
              bbox_to_anchor=(1.08, 0.55), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_atom_atom_contact.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _parse_args():
    p = argparse.ArgumentParser(
        description="Ligand atom × protein atom contact scatter (color = time)."
    )
    p.add_argument("--psf",     required=True)
    p.add_argument("--dcd",     required=True, nargs="+")
    p.add_argument("--segname", required=True)
    p.add_argument("--cutoff",  type=float, default=6.0,
                   help="Contact residue detection cutoff (default: 6.0 Å)")
    p.add_argument("--atom-cutoff", type=float, default=5.0,
                   help="Atom-atom contact cutoff (default: 5.0 Å)")
    p.add_argument("--output",  default="md_analysis")
    p.add_argument("--stride",  type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis
    args = _parse_args()
    data = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    aa   = analyze(data["u"], data["ligand"], data["protein"],
                   data["contact_resids"], data["times"], args.stride,
                   cutoff=args.atom_cutoff)
    plot(aa, data["contact_resids"], data["protein"], args.output, args.atom_cutoff)
