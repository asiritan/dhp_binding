"""
Hydrogen bond timeline heatmap (binary) + frequency bar chart.

Standalone: python plot_hbonds.py --psf system.psf --dcd traj.dcd --segname BEN
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba

import plot_style
plot_style.apply()

from md_utils import VSD_DOMAINS, VSD_COLORS, assign_domain

BAR_ALPHA = 0.55
BAR_FRACTION_OF_ROW = 0.22   # how wide the overlay-bar gutter is, as a fraction of the time span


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


def _timeline_overlay(idata, times, protein, title, path, show_all=False):
    """Same data as _timeline_and_freq, but the frequency bar is drawn as a
    semi-transparent, domain-colored bar in a dedicated gutter appended to
    the right of the timeline's own time axis -- one set of axes instead of
    two side-by-side panels (2026-12-19 request). The gutter is appended
    AFTER the real time range, not drawn over it, so no timeline pixel is
    obscured."""
    matrix = idata["matrix"]
    all_resids = idata["resids"]
    freq = matrix.mean(axis=0) * 100

    if show_all:
        active = np.arange(len(all_resids))
    else:
        active = np.where(freq > 0)[0]
    if len(active) == 0:
        print(f"  No {title} contacts found — skipping overlay plot.")
        return

    mat = matrix[:, active]
    freq_a = freq[active]
    resids = [all_resids[i] for i in active]

    resid_to_name = {res.resid: res.resname for res in protein.residues}
    labels = [f"{resid_to_name.get(r,'?')}{r}" for r in resids]
    colors = [VSD_COLORS[assign_domain(r)] for r in resids]

    n_rows = len(resids)
    fig, ax = plt.subplots(figsize=(14, max(4, n_rows * 0.35 + 3)))
    ax.imshow(mat.T, aspect="auto", origin="lower",
              extent=[times.min(), times.max(), -0.5, n_rows - 0.5],
              cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    time_ticks = [t for t in ax.get_xticks() if times.min() <= t <= times.max()]

    t_span = times.max() - times.min()
    gutter_width = t_span * BAR_FRACTION_OF_ROW
    gutter_start = times.max() + t_span * 0.02
    for i, pct in enumerate(freq_a):
        width = gutter_width * (pct / 100.0)
        ax.barh(i, width, left=gutter_start, height=0.9,
                color=to_rgba(colors[i], BAR_ALPHA), edgecolor="none", zorder=2)
    ax.plot([gutter_start, gutter_start], [-0.5, n_rows - 0.5], color="k", linewidth=0.7, zorder=3)
    ax.set_xlim(times.min(), gutter_start + gutter_width)
    ax.set_xticks(time_ticks)

    # Dedicated tick axis for the gutter (0/50/100%), instead of hard-to-read
    # text crammed at the data edge.
    def _to_pct(x):
        return (x - gutter_start) / gutter_width * 100

    def _from_pct(p):
        return gutter_start + p / 100 * gutter_width

    ax_pct = ax.secondary_xaxis(0, functions=(_to_pct, _from_pct))
    ax_pct.set_xticks([0, 50, 100])
    ax_pct.set_xticklabels(["0%", "50%", "100%"], fontsize=8)
    ax_pct.tick_params(length=3)

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(labels, fontsize=9)
    for tick, col in zip(ax.get_yticklabels(), colors):
        tick.set_color(col)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Protein residue")
    ax.set_title(f"{title} — contact timeline")

    patches = [mpatches.Patch(color=VSD_COLORS[d], label=d)
               for d in list(VSD_DOMAINS.keys()) + ["Pore/Linker"]]
    ax.legend(handles=patches, loc="upper left",
              bbox_to_anchor=(1.12, 1), borderaxespad=0, framealpha=0.9, title="Domain")

    fig.text(0.5, -0.02, "Right gutter = contact frequency, 0-100%, domain-colored.",
              ha="center", va="top", fontsize=8.5)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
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
    _timeline_overlay(
        interaction_data["hbonds"], times, protein,
        "Hydrogen Bonds (D-A 3.0–3.5 Å, angle >120°)",
        f"{output_prefix}_hbonds_overlay.png",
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
