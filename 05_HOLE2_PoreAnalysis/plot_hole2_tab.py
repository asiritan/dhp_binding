import pandas as pd
import matplotlib.pyplot as plt
import itertools

# User settings

excel_file = "master_hole_results.xlsx"
specific_tab = "3-relaxed"  # Set to None for all tabs, or "cryo" (or other tab name) for a single tab
line_width = 2        # Adjust line thickness
#marker_cycle = ['o', 's', '^', 'D', 'v', '*', 'x']   # markers for models
legend_outside = True  # True to place legend outside


# Load data

if specific_tab is None:
    sheets = pd.read_excel(excel_file, sheet_name=None, header=[0, 1])
else:
    df = pd.read_excel(excel_file, sheet_name=specific_tab, header=[0, 1])
    sheets = {specific_tab: df}


# Colors and Markers

colors = plt.rcParams['axes.prop_cycle'].by_key()['color'] # default matplotlib colors
#marker_cycle = itertools.cycle(marker_cycle)
color_cycle = itertools.cycle(colors)


# Plotting

plt.figure(figsize=(8, 6))

for tabname, df in sheets.items():
    # Normalize subheaders
    df.columns = df.columns.set_levels(
    df.columns.levels[1].str.strip().str.lower(),
    level=1
    )

for model in df.columns.levels[0]:
    if pd.isna(model):
        continue

    subcols = df[model].columns.tolist()
    z_col = [c for c in subcols if 'z_coordinate' in c][0]
    radius_col = [c for c in subcols if 'radius' in c][0]

    plt.plot(
        df[model][radius_col],
        df[model][z_col],
        label=f"{model}",
        linewidth=line_width,
        color=next(color_cycle),
        #marker=next(marker_cycle),
        #markersize=6
    )

plt.xlabel("Pore Radius (Å)")
plt.ylabel("Z-Axis")
plt.title("Pore Radius for CaV1.2 Rank 3 Relaxed Models")

plt.ylim(-50, 40) #Optional Zoom
plt.xlim(-1, 10)
#plt.gca().invert_yaxis() # invert the y-axis

# Legend placement

if legend_outside:
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
else:
    plt.legend()

plt.tight_layout()
plt.show()
