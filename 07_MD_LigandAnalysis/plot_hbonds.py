"""
Hydrogen bond timeline heatmap (binary) + frequency bar chart.

Standalone: python plot_hbonds.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain


def _timeline_and_freq(idata, times, protein, title, path, show_all=False):
    matrix = idata["matrix"]                        # (n_frames, n_res) bool
    all_resids = idata["resids"]
    freq   = matrix.mean(axis=0) * 100             # % of frames

    if show_all:
        # Curated focus-residue list: always show every residue, even 0%,
        # so the figure is directly comparable across systems/mutants.
        active = np.arange(len(all_resids))
    else:
        # Dynamic cutoff-detected list: only show residues with any contact
        active = np.where(freq > 0)[0]
    if len(active) == 0:
        print(f"  No {title} contacts found — skipping plot.")
        return

    mat    = matrix[:, active]
    freq_a = freq[active]
    resids = [all_resids[i] for i in active]

    # Labels
    resid_to_name = {res.resid: res.resname for res in protein.residues}
    labels = [f"{resid_to_name.get(r,'?')}{r}" for r in resids]
    colors = [VSD_COLORS[assign_domain(r)] for r in resids]

    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(16, max(4, len(resids)*0.35+3)),
                                      gridspec_kw={"width_ratios": [3, 1]})

    # Timeline
    ax_t.imshow(mat.T, aspect="auto", origin="lower",
                extent=[times.min(), times.max(), -0.5, len(resids)-0.5],
                cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    # Tick labels stay smaller than the shared base size deliberately: this
    # axis can carry many contact residues at once.
    ax_t.set_yticks(range(len(resids)))
    ax_t.set_yticklabels(labels, fontsize=9)
    for tick, col in zip(ax_t.get_yticklabels(), colors):
        tick.set_color(col)
    ax_t.set_xlabel("Time (ns)")
    ax_t.set_ylabel("Protein residue")
    ax_t.set_title(f"{title} — contact timeline")

    # Frequency bar chart
    bars = ax_f.barh(range(len(resids)), freq_a, color=colors, edgecolor="k", linewidth=0.4)
    ax_f.set_yticks(range(len(resids)))
    ax_f.set_yticklabels(labels, fontsize=9)
    for tick, col in zip(ax_f.get_yticklabels(), colors):
        tick.set_color(col)
    ax_f.set_xlabel("% of frames")
    ax_f.set_title("Contact frequency")
    ax_f.set_xlim(0, 100)

    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax_f.legend(handles=patches, loc="upper left",
                bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.9, title="Domain")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot(interaction_data, times, protein, output_prefix="md_analysis"):
    _timeline_and_freq(
        interaction_data["hbonds"], times, protein,
        "Hydrogen Bonds (D-A 3.0–3.5 Å, angle >120°)",
        f"{output_prefix}_hbonds.png",
        show_all=True,
    )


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
    args = _parse_args()
    data  = run_full_analysis(args.psf, args.dcd, args.segname, args.cutoff, args.stride)
    idata = analyze_interactions(data["u"], data["ligand"], data["protein"],
                                 data["contact_resids"], data["times"], args.stride)
    plot(idata, data["times"], data["protein"], args.output)
