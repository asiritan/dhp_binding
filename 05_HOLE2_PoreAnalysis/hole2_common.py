#!/usr/bin/env python3
"""
hole2_common.py -- shared data loading for the Rank1-3 HOLE2 pore-radius
plots (plot_hole2_selected_models.py's Rank1 style, extended to Rank2/3 and
to z~0-centered views).

Two source files, two header layouts, unified behind one return shape
(dict: bare mutant name -> DataFrame[z, radius]):
  - Rank1:  ../../Rank1/4_Hole2/hole2_cav12models.xlsx -- bare model-name
    header, "xyz" z-column header.
  - Rank2/3: master_hole_results.xlsx (copied in from the external Hole2
    project's merge_hole_results.py output) -- "{mutant}_R{rank}_{NR|Rel}"
    header, "z_coordinate" z-column header.

Also provides the Rank1<-->Rank2/3 z-frame offset: the project's own Rank1
HOLE2 run was superimposed onto 8FD7's OPM-oriented frame before HOLE2 (per
manuscript 2.2), landing around z=166-235; the external Rank2/3 batch was not
superimposed onto that same frame, landing near z=0 -- confirmed 2026-12-18
by comparing WT/E1135K/G402S/I1186T/Q1060M's own (min+max)/2 midpoints
between Rank1 and Rank2/3 (G406R/T1056Y excluded, not used in this project):
consistently ~200-209 vs. ~-3 to +5, i.e. a ~constant ~204 A offset, not a
different orientation/scale (span and shape per mutant are comparable once
shifted) -- so a single additive z-shift per (rank, group) is a valid fix,
confirmed against the actual profiles, not assumed.
"""

from pathlib import Path
import openpyxl
import pandas as pd

RANK1_EXCEL = Path("../../Rank1/4_Hole2/hole2_cav12models.xlsx")
MERGED_EXCEL = Path("master_hole_results.xlsx")

MODEL_COLORS = {
    "WT": "black",
    "E1135K": "yellowgreen",
    "G402S": "forestgreen",
    "I1186T": "#6A506E",
    "Q1060M": "#277479",
}
WANTED_MODELS = list(MODEL_COLORS.keys())
RANK_STYLES = {1: "solid", 2: "dashed", 3: "dotted"}


def load_rank1(sheet_name, wanted_models=WANTED_MODELS):
    wb = openpyxl.load_workbook(RANK1_EXCEL, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = ws.iter_rows(values_only=True)
    header1 = next(rows)
    header2 = next(rows)
    data_rows = list(rows)

    blocks = {}
    for col_idx, val in enumerate(header1):
        if val is not None:
            blocks[str(val).strip().lower()] = col_idx

    out = {}
    for base_name in wanted_models:
        key = base_name.lower()
        if key not in blocks:
            print(f"WARNING: no column for '{base_name}' in Rank1 sheet '{sheet_name}'")
            continue
        start = blocks[key]
        assert str(header2[start]).strip().lower() == "xyz"
        assert str(header2[start + 1]).strip().lower() == "radius"
        z_vals, r_vals = [], []
        for row in data_rows:
            z, r = row[start], row[start + 1]
            if z is None or r is None:
                continue
            z_vals.append(z)
            r_vals.append(r)
        out[base_name] = pd.DataFrame({"z": z_vals, "radius": r_vals})
    return out


def load_rank_n(sheet_name, rank_suffix, wanted_models=WANTED_MODELS):
    wb = openpyxl.load_workbook(MERGED_EXCEL, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = ws.iter_rows(values_only=True)
    header1 = next(rows)
    header2 = next(rows)
    data_rows = list(rows)

    blocks = {}
    for col_idx, val in enumerate(header1):
        if val is None:
            continue
        name = str(val).strip()
        if name.endswith(rank_suffix):
            blocks[name[: -len(rank_suffix)].lower()] = col_idx

    out = {}
    for base_name in wanted_models:
        key = base_name.lower()
        if key not in blocks:
            print(f"WARNING: no column for '{base_name}' in sheet '{sheet_name}'")
            continue
        start = blocks[key]
        assert str(header2[start]).strip().lower() == "z_coordinate"
        assert str(header2[start + 1]).strip().lower() == "radius"
        z_vals, r_vals = [], []
        for row in data_rows:
            z, r = row[start], row[start + 1]
            if z is None or r is None:
                continue
            z_vals.append(z)
            r_vals.append(r)
        out[base_name] = pd.DataFrame({"z": z_vals, "radius": r_vals})
    return out


def load_rank(rank, group):
    """group: 'Nonrelaxed' or 'Relaxed'. Returns {mutant: df} for that
    rank/group, from Rank1's own file (rank==1) or the merged file."""
    if rank == 1:
        sheet = "nonrelaxed" if group == "Nonrelaxed" else "relaxed"
        return load_rank1(sheet)
    suffix = f"_R{rank}_{'NR' if group == 'Nonrelaxed' else 'Rel'}"
    sheet = f"{rank}-nonrelaxed" if group == "Nonrelaxed" else f"{rank}-relaxed"
    return load_rank_n(sheet, suffix)


def rank_offset(rank, group, wanted_models=WANTED_MODELS):
    """Mean (Rank1 midpoint - this rank's midpoint) over models present in
    both, where midpoint = (z.min()+z.max())/2 of that model's own profile.
    Returns 0.0 for rank==1."""
    if rank == 1:
        return 0.0
    rank1_data = load_rank(1, group)
    rankn_data = load_rank(rank, group)
    diffs = []
    for m in wanted_models:
        if m in rank1_data and m in rankn_data:
            mid1 = (rank1_data[m]["z"].min() + rank1_data[m]["z"].max()) / 2
            midn = (rankn_data[m]["z"].min() + rankn_data[m]["z"].max()) / 2
            diffs.append(mid1 - midn)
    return sum(diffs) / len(diffs) if diffs else 0.0


def center_on_own_midpoint(df):
    """Shift one model's own (z, radius) profile so its own (min+max)/2
    lands at z=0 -- used for the z~0 views, independent of any shared
    rank-level offset."""
    mid = (df["z"].min() + df["z"].max()) / 2
    out = df.copy()
    out["z"] = out["z"] - mid
    return out
