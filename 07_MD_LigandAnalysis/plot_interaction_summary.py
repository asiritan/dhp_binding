"""
Interaction summary: grouped bar chart per residue showing fraction of time
with each interaction type (H-bond, hydrophobic, salt bridge, pi-stacking).

Standalone: python plot_interaction_summary.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain

ITYPE_COLORS = {
    "H-bond":       "#0072B2",
    "Hydrophobic":  "#E69F00",
    "Salt bridge":  "#009E73",
    "Pi-stacking":  "#CC79A7",
}


def plot(interaction_data, times, protein, output_prefix="md_analysis"):
    # Each interaction type carries its OWN residue list (hbonds/hydrophobic
    # use curated focus lists; saltbridges/pistacking use dynamic
    # cutoff-detected / aromatic-focus lists) — they are not assumed to
    # share indexing. Build the union of every residue that appears in any
    # of the four, then look each one up in its own type's list.
    itype_keys = {"H-bond": "hbonds", "Hydrophobic": "hydrophobic",
                  "Salt bridge": "saltbridges", "Pi-stacking": "pistacking"}

    per_type_freq = {}   # itype -> {resid: pct}
    all_resids = set()
    for itype, key in itype_keys.items():
        d = interaction_data[key]
        resids = d["resids"]
        freq = d["matrix"].mean(axis=0) * 100 if d["matrix"].size else np.zeros(len(resids))
        per_type_freq[itype] = dict(zip(resids, freq))
        all_resids.update(resids)

    resids = sorted(all_resids)
    freqs = {itype: np.array([per_type_freq[itype].get(r, 0.0) for r in resids])
              for itype in itype_keys}

    # Keep only residues with any interaction
    any_active = np.zeros(len(resids), dtype=bool)
    for f in freqs.values():
        any_active |= (f > 0)
    active_idx = np.where(any_active)[0]

    if not len(active_idx):
        print("  No interaction data to summarize.")
        return

    resid_to_name = {res.resid: res.resname for res in protein.residues}
    active_resids = [resids[i] for i in active_idx]
    labels = [f"{resid_to_name.get(r,'?')}{r}" for r in active_resids]

    n_res  = len(active_idx)
    n_type = len(ITYPE_COLORS)
    width  = 0.18
    x      = np.arange(n_res)

    fig, ax = plt.subplots(figsize=(max(12, n_res*0.6+3), 5))

    for ti, (itype, color) in enumerate(ITYPE_COLORS.items()):
        vals = freqs[itype][active_idx]
        offset = (ti - n_type/2 + 0.5) * width
        ax.bar(x + offset, vals, width=width, color=color,
               edgecolor="k", linewidth=0.3, label=itype)

    ax.set_xticks(x)
    # Stays smaller than the shared base size deliberately: this axis can
    # carry many active residues.
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    # Color x-labels by domain
    for tick, r in zip(ax.get_xticklabels(), active_resids):
        tick.set_color(VSD_COLORS[assign_domain(r)])

    ax.set_ylabel("% of frames")
    ax.set_ylim(0, 110)
    ax.set_title("Interaction Type Summary per Residue")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    # Interaction type legend
    ax.legend(title="Interaction",
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9)

    # Domain color legend below
    domain_patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
                      for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax.legend(handles=domain_patches, title="Domain (x-label color)",
              loc="upper left", bbox_to_anchor=(1.01, 0.55), borderaxespad=0, framealpha=0.9)

    # Re-add interaction legend on top (second call replaces first)
    from matplotlib.lines import Line2D
    ileg = [mpatches.Patch(color=c, label=k) for k, c in ITYPE_COLORS.items()]
    ax.add_artist(ax.legend(handles=ileg, title="Interaction",
                            loc="upper left", bbox_to_anchor=(1.01, 1.0),
                            borderaxespad=0, framealpha=0.9))
    ax.legend(handles=domain_patches, title="Domain (x-label color)",
              loc="upper left", bbox_to_anchor=(1.01, 0.58), borderaxespad=0, framealpha=0.9)

    fig.tight_layout()
    path = f"{output_prefix}_interaction_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--psf",     required=True)
    p.add_argument("--dcd",     required=True, nargs="+")
    p.add_argument("--segname", required=True)
    p.add_argument("--cutoff",  type=float, default=6.0)
    p.add_argument("--output",  default="md_analysis")
    p.add_argument("--stride",  type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    from md_utils import run_full_analysis, analyze_interactions
    args  = _parse_args()
    data  = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    idata = analyze_interactions(data["u"], data["ligand"], data["protein"],
                                 data["contact_resids"], data["times"], args.stride)
    plot(idata, data["times"], data["protein"], args.output)
