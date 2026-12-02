"""Figure 2: each frontotemporal ratio by group (bar = median, whisker = interquartile range, dotted line = cut point)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ALL_KEYS, CONTROL_KEYS, DERIVED, GROUP_COLOURS, GROUP_SHORT, LABELS, OUT, style

style()
d = pd.read_csv(f"{DERIVED}/clinical.csv").merge(pd.read_csv(f"{DERIVED}/metrics_patients.csv"), on="pid")
c = pd.read_csv(f"{DERIVED}/metrics_controls.csv")
cuts = json.load(open(f"{OUT}/cut_points.json"))
groups = list(GROUP_COLOURS)
ratios = [k for k in ALL_KEYS if k != "ft_windex"]  # the w-index is a z-score, not a ratio

fig, axes = plt.subplots(2, 4, figsize=(10, 6.4))
rng = np.random.default_rng(0)
for i, (ax, k) in enumerate(zip(axes.flat, ratios)):
    for j, g in enumerate(groups):
        if g == "Controls" and k not in CONTROL_KEYS:
            continue
        v = (c[k] if g == "Controls" else d.loc[d.group == g, k]).dropna()
        ax.scatter(j + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=GROUP_COLOURS[g], alpha=0.7, linewidths=0)
        q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
        ax.plot([j - 0.25, j + 0.25], [med, med], color="black", lw=1.4)
        ax.plot([j, j], [q1, q3], color="black", lw=1.0)
    ax.axhline(cuts[LABELS[k]], ls=":", color="black", lw=0.9)
    ax.set_title(f"({chr(97 + i)}) {LABELS[k]}", fontsize=10)
    ax.set_xticks(range(len(groups)), [GROUP_SHORT[g] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    if i % 4 == 0:
        ax.set_ylabel("Frontotemporal ratio")
fig.tight_layout()
fig.savefig(f"{OUT}/Fig2.png", dpi=300)
fig.savefig(f"{OUT}/Fig2.pdf")
