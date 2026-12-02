"""Frontotemporal metrics: DATA/derived/metrics_patients.csv and metrics_controls.csv."""
import numpy as np
import pandas as pd

from common import DERIVED, FT_REGIONS, controls, ratios

reg_p = pd.read_csv(f"{DERIVED}/regional_patients.csv")
reg_c = pd.read_csv(f"{DERIVED}/regional_controls.csv", dtype={"pid": str})
clin = pd.read_csv(f"{DERIVED}/clinical.csv").set_index("pid")
ctl = controls().set_index("control_id")
reg_c = reg_c[reg_c.pid.isin(ctl.index)]
mp, mc = ratios(reg_p), ratios(reg_c)


def design(d):
    return np.c_[np.ones(len(d)), d.age_scan.values, d.sex_male.values]


# w-index: mean over the 40 regions of the w-score of region / whole brain, fitted on age and sex in the controls
Xc, Xp = design(ctl.loc[reg_c.pid]), design(clin.loc[reg_p.pid])
wp, wc = [], []
for n in FT_REGIONS:
    yc = (reg_c[f"aal3_{n}"] / reg_c.ref_whole_brain).values
    yp = (reg_p[f"aal3_{n}"] / reg_p.ref_whole_brain).values
    beta = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    resid = yc - Xc @ beta
    sd = np.sqrt((resid ** 2).sum() / (len(yc) - Xc.shape[1]))
    wp.append((yp - Xp @ beta) / sd)
    wc.append(resid / sd)
mp["ft_windex"] = np.mean(wp, axis=0)
mc["ft_windex_insample"] = np.mean(wc, axis=0)  # display only

mc.merge(ctl, left_on="pid", right_index=True).to_csv(f"{DERIVED}/metrics_controls.csv", index=False)
mp.to_csv(f"{DERIVED}/metrics_patients.csv", index=False)
print(mp.describe().T.round(3))
