"""Print the report and render a dependency-free SVG from saved measurements."""
import json
from pathlib import Path
from statistics import mean, stdev

data = json.loads(Path("results.json").read_text())

rows = []
for name, values in data["test"].items():
    rows.append([name] + [f"{values[k]:.3f}" for k in ("mrr","hit1","hit5")])
header = ["Method","MRR","Hit@1","Hit@5"]
chart = [(r[0], float(r[3])) for r in rows]
title = "Fraction of queries with a top-five match"

for row in [header, ["---"]*len(header), *rows]:
    print("| " + " | ".join(row) + " |")

height = 90+len(chart)*38
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" font-family="sans-serif">',
         '<rect width="100%" height="100%" rx="12" fill="#102437"/>',
         f'<text x="24" y="36" fill="white" font-size="21">{title}</text>']
for i, (label, value) in enumerate(chart):
    y = 60+i*38
    color = "#64e2c8" if i % 2 == 0 else "#92bcff"
    parts.extend([f'<text x="24" y="{y+16}" fill="white">{label}</text>',
                  f'<rect x="220" y="{y}" width="480" height="20" rx="4" fill="#294258"/>',
                  f'<rect x="220" y="{y}" width="{480*value}" height="20" rx="4" fill="{color}"/>',
                  f'<text x="720" y="{y+16}" fill="white">{value:.3f}</text>'])
Path("comparison.svg").write_text("\n".join(parts+["</svg>"])+"\n")
