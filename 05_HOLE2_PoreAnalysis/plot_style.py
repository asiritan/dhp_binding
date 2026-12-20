"""
plot_style.py -- shared matplotlib rcParams for every figure in this manuscript's
apo-side analysis (2.5_Analysis/Apo-PocketGeometry/) and BEN-side analysis
(4.5_Analysis/MD-LigandAnalysis/, identical copy there), so every plot uses the
same font family and large-enough sizes (2026-12-18, user request: "make sure ALL
the fonts match in this publication and that they are large enough to see").

Call apply() once, before creating any figure (right after importing matplotlib).
Sizes are deliberately larger than matplotlib's defaults. A script with unusually
dense labels (e.g. an 11x11 heatmap's residue tick labels) may still need a smaller
explicit fontsize on just that one call -- that's a legibility necessity from label
density, not a departure from the shared style, and should stay as small an
override as actually needed.
"""
import matplotlib.pyplot as plt

FONT_FAMILY = "sans-serif"
FONT_SANS = ["Arial", "Helvetica", "DejaVu Sans"]

BASE_SIZE = 12
TITLE_SIZE = 14
LABEL_SIZE = 13
TICK_SIZE = 11
LEGEND_SIZE = 11
FIGURE_TITLE_SIZE = 15


def apply():
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.sans-serif": FONT_SANS,
        "font.size": BASE_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "figure.titlesize": FIGURE_TITLE_SIZE,
    })
