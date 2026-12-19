"""
MD Analysis Orchestrator — runs all (or selected) plot scripts in one go.
Analysis passes are shared across plots to minimize trajectory reads.

Usage:
    python md_analysis.py --psf system.psf --dcd traj.dcd --segname BEN
    python md_analysis.py --psf system.psf --dcd traj.dcd --segname BEN \\
        --plots trajectory heatmap hbonds contact_frequency rmsd

    AMBER-native input (no VMD/dcd conversion needed) — pass a plain-PDB
    companion topology plus production .nc segments, in any order; they're
    sorted by the segment number in the filename (step7.2 before step7.10).
    The companion PDB, not the raw parm7, because step5_input.parm7 is a
    Chamber-style/CHARMM36 prmtop and MDAnalysis refuses to parse those
    directly (confirmed in the psf-vs-parm7 pilot cross-check, 2026-12-07) —
    generate it once per system with make_companion_pdb.py. --native-psf (the
    same system's own step5_input.psf) is also required, to restore native
    resid/resname that cpptraj's companion-PDB write discards — it's never
    loaded as coordinates, just used to relabel the loaded topology:
    python md_analysis.py --topology topology.pdb --nc step7.*_production.nc \\
        --native-psf step5_input.psf --segname BEN

Available plots (pass any subset to --plots, or omit for all):
    trajectory            Ligand COM two-panel (full + zoomed)
    heatmap               Distance heatmap (residue × time)
    hbonds                Hydrogen bond timeline + frequency (focus residues only)
    hydrophobic           Hydrophobic contact timeline + frequency (focus residues only)
    saltbridges           Salt bridge timeline + frequency
    pistacking            Pi-stacking distance + angle timelines (focus aromatics only)
    rmsd                  Ligand RMSD + COM Z over time
    rmsf_ligand           Per-atom RMSF of ligand heavy atoms
    rmsf_pocket           Cα RMSF of binding pocket residues
    contact_frequency     Residue contact frequency bar chart
    interaction_summary   Grouped bar chart of all interaction types
    atom_residue_contact  Ligand atom × residue contact scatter (color=time)
    atom_atom_contact     Ligand atom × protein atom contact scatter (color=time)

Dropped during cleanup (2026-10-22): 3d_ligand (debug-only atom cloud view)
and z_position (duplicated the COM-Z panel already in the rmsd plot). Both
scripts still exist standalone if ever needed again, just not wired in here.
"""

import argparse
import re
from md_utils import run_full_analysis, analyze_interactions, run_extended_analysis

ALL_PLOTS = [
    "trajectory", "heatmap",
    "hbonds", "hydrophobic", "saltbridges", "pistacking",
    "rmsd", "rmsf_ligand", "rmsf_pocket",
    "contact_frequency", "interaction_summary",
    "atom_residue_contact", "atom_atom_contact",
]

INTERACTION_PLOTS = {"hbonds", "hydrophobic", "saltbridges", "pistacking", "interaction_summary"}
EXTENDED_PLOTS    = {"rmsd", "rmsf_ligand", "rmsf_pocket", "atom_residue_contact"}


def _segment_number(path):
    """Sort key for step7.<N>_production.nc (or step6.<N>_equilibration.nc) so
    step7.10 sorts after step7.2, not lexicographically before it."""
    m = re.search(r"\.(\d+)_", path)
    return int(m.group(1)) if m else path


def resolve_topology_trajectory(args):
    """Pick --psf/--dcd or --topology/--nc (exactly one pair) and return
    (topology, trajectory) ready to hand to run_full_analysis.

    --topology must be a plain PDB (e.g. from make_companion_pdb.py), not the
    raw Chamber-style parm7 — MDAnalysis can't parse that format directly.
    --native-psf is required alongside it: cpptraj renumbers residues from 1
    when writing that companion PDB, discarding the native/literature resid
    numbering FOCUS_HBOND_RESIDS/FOCUS_HYDROPHOBIC_RESIDS depend on (confirmed
    in the psf-vs-companion-PDB pilot cross-check, 2026-12-07) — the system's
    own step5_input.psf is used to restore it (see restore_native_numbering
    in md_utils.py)."""
    have_psf = args.psf is not None and args.dcd is not None
    have_amber = args.topology is not None and args.nc is not None
    if have_psf and have_amber:
        raise SystemExit("Provide --psf/--dcd OR --topology/--nc, not both.")
    if have_psf:
        return args.psf, args.dcd
    if have_amber:
        if args.native_psf is None:
            raise SystemExit("--topology/--nc requires --native-psf (the system's own "
                              "step5_input.psf) to restore native residue numbering.")
        return args.topology, sorted(args.nc, key=_segment_number)
    raise SystemExit("Provide --psf/--dcd or --topology/--nc.")


def parse_args():
    p = argparse.ArgumentParser(
        description="MD simulation analysis orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--psf",         default=None)
    p.add_argument("--dcd",         default=None, nargs="+")
    p.add_argument("--topology",    default=None,
                   help="Plain-PDB companion topology (from make_companion_pdb.py), "
                        "used with --nc instead of --psf/--dcd. NOT the raw parm7 — "
                        "it's Chamber-style and MDAnalysis can't parse that directly.")
    p.add_argument("--nc",          default=None, nargs="+",
                   help="AMBER production .nc segments (any order; sorted by the "
                        "segment number in the filename before loading)")
    p.add_argument("--native-psf",  default=None,
                   help="The system's own step5_input.psf, used only to restore native "
                        "resid/resname onto --topology (never loaded as coordinates). "
                        "Required with --topology/--nc.")
    p.add_argument("--segname",     required=True)
    p.add_argument("--cutoff",      type=float, default=6.0,
                   help="Contact detection cutoff in Å (default: 6.0)")
    p.add_argument("--atom-cutoff", type=float, default=5.0,
                   help="Atom-residue contact scatter cutoff in Å (default: 5.0)")
    p.add_argument("--stride",      type=int,   default=1)
    p.add_argument("--output",      default="md_analysis")
    p.add_argument("--plots",       nargs="+", choices=ALL_PLOTS, default=ALL_PLOTS,
                   metavar="PLOT",
                   help="Which plots to generate. Default: all.")
    p.add_argument("--pad",         type=float, default=20.0,
                   help="Zoom padding in Å for trajectory plot (default: 20)")
    p.add_argument("--hbond-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HBOND_RESIDS (md_utils.py) for systems with "
                        "different residue numbering, e.g. 8FD7 — use "
                        "map_8fd7_residues.py to derive these via sequence alignment.")
    p.add_argument("--hydrophobic-resids", type=int, nargs="+", default=None,
                   help="Override FOCUS_HYDROPHOBIC_RESIDS (md_utils.py), same reason "
                        "as --hbond-resids.")
    return p.parse_args()


def main():
    args    = parse_args()
    enabled = set(args.plots)
    print(f"Plots enabled: {', '.join(sorted(enabled))}\n")

    # ---- Base analysis (always needed) ----
    topology, trajectory = resolve_topology_trajectory(args)
    data = run_full_analysis(topology, trajectory, args.segname, args.cutoff, args.stride,
                              native_psf=args.native_psf)

    # ---- Interaction analysis (one shared pass) ----
    idata = None
    if enabled & INTERACTION_PLOTS:
        print("\nRunning interaction analysis (H-bonds + combined pass)...")
        idata = analyze_interactions(
            data["u"], data["ligand"], data["protein"],
            data["contact_resids"], data["times"], args.stride,
            hbond_resids=args.hbond_resids,
            hydrophobic_resids=args.hydrophobic_resids,
        )

    # ---- Extended analysis (one combined pass) ----
    ext = None
    if enabled & EXTENDED_PLOTS:
        print("\nRunning extended analysis (RMSD, RMSF, Z, atom contacts)...")
        ext = run_extended_analysis(
            data["u"], data["ligand"], data["protein"],
            data["contact_resids"], data["times"], args.stride,
            atom_contact_cutoff=args.atom_cutoff,
        )

    print("\nGenerating plots...")

    if "trajectory" in enabled:
        import plot_trajectory
        plot_trajectory.plot(
            data["com_xy"], data["times"], data["ca"], data["ca_mean"][:, :2],
            output_prefix=args.output, pad=args.pad,
        )

    if "heatmap" in enabled:
        import plot_heatmap
        plot_heatmap.plot(
            data["dist_matrix"], data["times"], data["contact_resids"],
            data["protein"], output_prefix=args.output, cutoff=args.cutoff,
        )

    if "hbonds" in enabled:
        import plot_hbonds
        plot_hbonds.plot(idata, data["times"], data["protein"], args.output)

    if "hydrophobic" in enabled:
        import plot_hydrophobic
        plot_hydrophobic.plot(idata, data["times"], data["protein"], args.output)

    if "saltbridges" in enabled:
        import plot_saltbridges
        plot_saltbridges.plot(idata, data["times"], data["protein"], args.output)

    if "pistacking" in enabled:
        import plot_pistacking
        plot_pistacking.plot(idata, data["contact_resids"], data["times"],
                             data["protein"], args.output)

    if "rmsd" in enabled:
        import plot_rmsd
        plot_rmsd.plot(ext, data["times"], args.output)

    if "rmsf_ligand" in enabled:
        import plot_rmsf_ligand
        plot_rmsf_ligand.plot(ext, args.output)

    if "rmsf_pocket" in enabled:
        import plot_rmsf_pocket
        plot_rmsf_pocket.plot(ext, args.output)

    if "contact_frequency" in enabled:
        import plot_contact_frequency
        plot_contact_frequency.plot(
            data["dist_matrix"], data["contact_resids"], data["times"],
            data["protein"], args.cutoff, args.output,
        )

    if "interaction_summary" in enabled:
        import plot_interaction_summary
        plot_interaction_summary.plot(idata, data["times"], data["protein"], args.output)

    if "atom_residue_contact" in enabled:
        import plot_atom_residue_contact
        plot_atom_residue_contact.plot(
            ext, data["contact_resids"], data["protein"],
            args.output, args.atom_cutoff,
        )

    if "atom_atom_contact" in enabled:
        import plot_atom_atom_contact
        print("\nRunning atom-atom contact analysis...")
        aa = plot_atom_atom_contact.analyze(
            data["u"], data["ligand"], data["protein"],
            data["contact_resids"], data["times"], args.stride,
            cutoff=args.atom_cutoff,
        )
        plot_atom_atom_contact.plot(
            aa, data["contact_resids"], data["protein"],
            args.output, args.atom_cutoff,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
