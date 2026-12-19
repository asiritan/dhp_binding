import sys
import pandas as pd
from pathlib import Path

logfile = sys.argv[1]
tag = logfile.replace(".log","")

z_vals = []
r_vals = []

with open(logfile) as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 2:
            try:
                z = float(parts[0])
                r = float(parts[1])
                z_vals.append(z)
                r_vals.append(r)
            except:
                pass

df = pd.DataFrame({
    "z_coordinate": z_vals,
    "radius": r_vals
})

outfile = f"{tag}_hole_results.xlsx"
df.to_excel(outfile, index=False)

print(f"Wrote {outfile}")
