"""Figure 3: ROC curves of every metric against PPD (a-c) and controls (e-g), with density plots of the best metric (d, h)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve

from common import ALL_KEYS, CONTROL_KEYS, DERIVED, GROUP_COLOURS, LABELS, METRIC_COLOURS, OUT, style

style()
d = pd.read_csv(f"{DERIVED}/clinical.csv").merge(pd.read_csv(f"{DERIVED}/metrics_patients.csv"), on="pid")
c = pd.read_csv(f"{DERIVED}/metrics_controls.csv")
cuts = json.load(open(f"{OUT}/cut_points.json"))
auc = pd.read_csv(f"{OUT}/table2.csv")
sel = {"All bvFTD": d.bvftd == 1, "Sporadic bvFTD": d.group == "Sporadic bvFTD", "C9orf72 bvFTD": d.group == "C9orf72 bvFTD"}
short = {"All bvFTD": "All bvFTD", "Sporadic bvFTD": "Sporadic", "C9orf72 bvFTD": "C9orf72"}
ppd = d[d.group == "PPD"]

fig = plt.figure(figsize=(10.5, 6.6))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.3], hspace=0.55, wspace=0.38)
for row, (comparator, comp, keys) in enumerate((("PPD", ppd, ALL_KEYS), ("controls", c, CONTROL_KEYS))):
    for col, grp in enumerate(sel):
        ax = fig.add_subplot(gs[row, col])
        case = d[sel[grp]]
        for k in keys:
            y = np.r_[np.ones(case[k].notna().sum()), np.zeros(comp[k].notna().sum())]
            fpr, tpr, _ = roc_curve(y, -np.r_[case[k].dropna(), comp[k].dropna()], drop_intermediate=False)  # low = disease
            ax.step(fpr, tpr, where="post", color=METRIC_COLOURS[k], lw=1.1)
        if comparator == "PPD":  # the radiology report's single operating point
            rep = pd.concat([case, ppd])
            rep = rep[rep.report_available == 1]
            pos = rep.report_concludes_ftd == 1
            sens = (pos & (rep.bvftd == 1)).sum() / (rep.bvftd == 1).sum()
            fpr = (pos & (rep.bvftd == 0)).sum() / (rep.bvftd == 0).sum()
            ax.plot(fpr, sens, "D", color="black", ms=6, zorder=5)
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("1 − specificity")
        if col == 0:
            ax.set_ylabel("Sensitivity")
        ax.set_title(f"({chr(97 + row * 4 + col)}) {short[grp]} vs {comparator}", fontsize=10)

    # density of the metric with the highest AUC against PPD among those also computed in controls
    grp = "Sporadic bvFTD" if row == 0 else "C9orf72 bvFTD"
    a = auc[(auc.comparison == f"{grp} vs PPD") & auc.metric.isin([LABELS[k] for k in CONTROL_KEYS])]
    label = a.sort_values("auc").metric.iloc[-1]
    k = {LABELS[x]: x for x in CONTROL_KEYS}[label]
    ax = fig.add_subplot(gs[row, 3])
    vals = [d.loc[d.group == grp, k].dropna(), ppd[k].dropna(), c[k].dropna()]
    allv = pd.concat(vals)
    xs = np.linspace(allv.min() - 0.05 * np.ptp(allv), allv.max() + 0.05 * np.ptp(allv), 400)
    for v, g in zip(vals, (grp, "PPD", "Controls")):
        yk = gaussian_kde(v)(xs)
        ax.plot(xs, yk, color=GROUP_COLOURS[g], lw=1.4)
        ax.fill_between(xs, yk, color=GROUP_COLOURS[g], alpha=0.15)
    ax.axvline(cuts[label], ls="--", color="black", lw=1)
    ax.set_xlabel(label)
    ax.set_ylabel("Density")
    ax.set_title(f"({chr(97 + row * 4 + 3)}) {short[grp]}, PPD, controls", fontsize=10)

lax = fig.add_subplot(gs[2, :])
lax.axis("off")
h1 = [Line2D([], [], color=METRIC_COLOURS[k], lw=1.6, label=LABELS[k]) for k in ALL_KEYS]
h1.append(Line2D([], [], marker="D", color="black", ls="", label="Radiology report"))
h2 = [Line2D([], [], color=GROUP_COLOURS[g], lw=1.6, label=g) for g in GROUP_COLOURS]
h2.append(Line2D([], [], color="black", ls="--", label="Cut point"))
lax.add_artist(lax.legend(handles=h1, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.15)))
lax.legend(handles=h2, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.25))
fig.savefig(f"{OUT}/Fig3.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/Fig3.pdf", bbox_inches="tight")
