"""Imaging statistics: Tables 1-3 and S3-S5, specificity in controls, cut points, correlations and scanner analyses."""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import (ALL_KEYS, CONTROL_KEYS, DERIVED, INTERNAL_KEYS, LABELS, MILD_ACE3, OUT, REPORT_KEYS,
                    accuracy_pairwise, auc, bootstrap_auc_ci, classification_summary, clinical, cochran_q,
                    delong_omnibus, delong_pairwise, dunn_test, holm, kruskal, loocv_predictions, median_iqr, miqr,
                    wilson_ci, youden_threshold)

BVFTD_GROUPS = {"All bvFTD": lambda d: d.bvftd == 1,
                "Sporadic bvFTD": lambda d: d.group == "Sporadic bvFTD",
                "C9orf72 bvFTD": lambda d: d.group == "C9orf72 bvFTD"}
METHODS = ALL_KEYS + list(REPORT_KEYS)
NAME = {**LABELS, **REPORT_KEYS}

d = clinical().merge(pd.read_csv(f"{DERIVED}/metrics_patients.csv"), on="pid", how="inner")
c = pd.read_csv(f"{DERIVED}/metrics_controls.csv")
c["group"], c["bvftd"] = "Controls", 0
ppd = d[d.group == "PPD"]
bv = d[d.bvftd == 1]


def pair(grp, comparator):
    comp = ppd if comparator == "PPD" else c
    return pd.concat([d[BVFTD_GROUPS[grp](d)].assign(y=1), comp.assign(y=0)], ignore_index=True)


def accuracy_tests(rep, name):
    right = rep[[f"correct_{m}" for m in METHODS]].astype(bool)
    right.columns = [NAME[m] for m in METHODS]
    q, df, p = cochran_q(right.values)
    return dict(comparison=name, cochran_q=q, df=df, p=p, n=len(rep)), accuracy_pairwise(right).assign(comparison=name)


# Table 1
allg = pd.concat([d, c], ignore_index=True)
allg["g"] = np.where(allg.group == "Other genetic bvFTD", np.nan, allg.group)
t1, t1_pw = [], []
for k in ALL_KEYS:
    r = {"metric": LABELS[k], "All bvFTD": miqr(*median_iqr(bv[k]))}
    for g in ("Sporadic bvFTD", "C9orf72 bvFTD", "PPD"):
        r[g] = miqr(*median_iqr(d.loc[d.group == g, k]))
    r["Controls"] = miqr(*median_iqr(c[k])) if k in CONTROL_KEYS else "na"
    sub = allg.dropna(subset=["g", k])
    r["kruskal_H"], r["kruskal_df"], r["kruskal_p"] = kruskal(sub[k], sub.g)
    t1_pw.append(dunn_test(sub[k], sub.g).assign(metric=LABELS[k]))
    r["mw_allbvftd_vs_PPD_p"] = stats.mannwhitneyu(bv[k].dropna(), ppd[k].dropna()).pvalue
    r["mw_allbvftd_vs_Controls_p"] = (stats.mannwhitneyu(bv[k].dropna(), c[k].dropna()).pvalue
                                      if k in CONTROL_KEYS else np.nan)
    t1.append(r)
t1 = pd.DataFrame(t1)
for col in ("mw_allbvftd_vs_PPD_p", "mw_allbvftd_vs_Controls_p"):
    t1[f"{col}_holm"] = holm(t1[col])

# Table 2
t2, t2_omni, t2_pw = [], [], []
for comparator, keys in (("PPD", ALL_KEYS), ("Controls", CONTROL_KEYS)):
    for grp in BVFTD_GROUPS:
        p = pair(grp, comparator).dropna(subset=keys)
        name = f"{grp} vs {comparator}"
        for k in keys:
            lo, hi = bootstrap_auc_ci(p.y, p[k])
            t2.append(dict(comparison=name, metric=LABELS[k], auc=auc(p.y, p[k]), lo=lo, hi=hi,
                           n_case=int(p.y.sum()), n_comp=int((p.y == 0).sum())))
        M = p[keys].values.T
        chi2, df, pv = delong_omnibus(p.y, M)
        t2_omni.append(dict(comparison=name, chi2=chi2, df=df, p=pv))
        t2_pw.append(delong_pairwise(p.y, M, [LABELS[k] for k in keys]).assign(comparison=name))

# Table 3: leave-one-out reads in all bvFTD and PPD; controls are read at the full-sample cut point
base = d[(d.bvftd == 1) | (d.group == "PPD")].copy()
missing = base[ALL_KEYS].isna().sum()
if missing.any():  # Cochran's Q and McNemar need every metric for every patient
    raise ValueError(f"patients missing a metric: {missing[missing > 0].to_dict()}")
cuts = {}
for k in ALL_KEYS:
    base[f"pred_{k}"] = loocv_predictions(base.bvftd, base[k])
    cuts[k] = youden_threshold(base.bvftd, base[k])
for col in REPORT_KEYS:
    base[f"pred_{col}"] = base[col] == 1
for m in METHODS:
    base[f"correct_{m}"] = base[f"pred_{m}"].astype(bool) == base.bvftd.astype(bool)
t3, t3_q, s3 = [], [], []
for grp, sel in BVFTD_GROUPS.items():
    sub = base[sel(base) | (base.group == "PPD")]
    rep = sub[sub.report_available == 1]
    name = f"{grp} vs PPD"
    for m in METHODS:
        s = classification_summary(rep.bvftd, rep[f"pred_{m}"].astype(bool))
        s_all = classification_summary(sub.bvftd, sub[f"pred_{m}"].astype(bool))
        t3.append(dict(comparison=name, method=NAME[m], **s, acc_all_patients=s_all["acc"], n_all=len(sub),
                       n_with_report=len(rep)))
    q, pw = accuracy_tests(rep, name)
    t3_q.append(q)
    s3.append(pw)
ctl_spec = []
for k in CONTROL_KEYS:
    pred = c[k].dropna() < cuts[k]
    k_ok, n = int((~pred).sum()), len(pred)
    lo, hi = wilson_ci(k_ok, n)
    ctl_spec.append(dict(metric=LABELS[k], cut=cuts[k], spec_controls=k_ok / n, lo=lo, hi=hi, misclassified=n - k_ok))

# Table S4: mild bvFTD vs PPD at the Table 3 cut points; reads in patients with a report, AUCs in all
s4, s4_q, s4_pw = [], [], []
for grp, sel in BVFTD_GROUPS.items():
    mild = base[(sel(base) & (base.ace3_or_conv >= MILD_ACE3)) | (base.group == "PPD")]
    rep = mild[mild.report_available == 1]
    name = f"Mild {grp} vs PPD"
    for m in METHODS:
        s = classification_summary(rep.bvftd, rep[f"pred_{m}"].astype(bool))
        r = dict(comparison=name, metric=NAME[m], auc=np.nan, auc_lo=np.nan, auc_hi=np.nan, balanced_acc=np.nan,
                 n_mild=int(rep.bvftd.sum()), n_ppd=int((rep.bvftd == 0).sum()), **s,
                 n_mild_auc=int(mild.bvftd.sum()), n_ppd_auc=int((mild.bvftd == 0).sum()))
        if m in ALL_KEYS:
            r["auc"] = auc(mild.bvftd, mild[m])
            r["auc_lo"], r["auc_hi"] = bootstrap_auc_ci(mild.bvftd, mild[m])
        else:
            r["balanced_acc"] = (s["sens"] + s["spec"]) / 2
        s4.append(r)
    q, pw = accuracy_tests(rep, name)
    s4_q.append(q)
    s4_pw.append(pw)

# Correlations in bvFTD, Holm within each variable
corr = []
for var in ("ace3_or_conv", "sx_duration_scan"):
    for k in ALL_KEYS:
        x = bv[[k, var]].dropna()
        rho, p = stats.spearmanr(x[k], x[var])
        corr.append(dict(variable=var, metric=LABELS[k], rho=rho, p=p, n=len(x)))
corr = pd.DataFrame(corr)
corr["p_holm"] = np.concatenate([holm(g.p) for _, g in corr.groupby("variable", sort=False)])

# Logistic models adjusted for age and sex
adj = []
sub = d[(d.bvftd == 1) | (d.group == "PPD")].dropna(subset=["age_scan", "sex_male"])
for k in ALL_KEYS:
    x = sub.dropna(subset=[k])
    X = sm.add_constant(x[[k, "age_scan", "sex_male"]])
    fit = sm.Logit(x.bvftd, X).fit(disp=0)
    adj.append(dict(metric=LABELS[k], auc_unadjusted=auc(x.bvftd, x[k]), auc_adjusted=auc(x.bvftd, -fit.predict(X)),
                    p_age=fit.pvalues["age_scan"], p_sex=fit.pvalues["sex_male"]))

# Table S5
spor = d[d.group == "Sporadic bvFTD"]
s5 = []
for name, case in {"Sporadic, negative genetic testing": spor[spor.genetic_test == "negative"],
                   "Sporadic, longitudinal imaging": spor[spor.longitudinal_imaging == 1],
                   "Sporadic, negative amyloid biomarkers": spor[spor.amyloid_negative == 1],
                   "All bvFTD, definite diagnosis": d[(d.bvftd == 1) & (d.certainty == "definite")]}.items():
    p = pd.concat([case.assign(y=1), ppd.assign(y=0)])
    s5 += [dict(subset=name, n=len(case), metric=LABELS[k], auc=auc(p.y, p[k])) for k in ALL_KEYS]

# Scanner vendor and voxel size
scan = []
sub = d[(d.bvftd == 1) | (d.group == "PPD")].dropna(subset=["manufacturer"])
for k in ALL_KEYS:
    r = {"metric": LABELS[k]}
    for g in ("PPD", "Sporadic bvFTD"):
        x = d[d.group == g].dropna(subset=["manufacturer", k])
        ge, si = x.loc[x.manufacturer == "GE", k], x.loc[x.manufacturer == "Siemens", k]
        r[f"{g}_GE"], r[f"{g}_Siemens"] = miqr(*median_iqr(ge)), miqr(*median_iqr(si))
        r[f"{g}_p"] = stats.mannwhitneyu(ge, si).pvalue if len(ge) and len(si) else np.nan
    x = sub.dropna(subset=[k]).copy()
    X = pd.get_dummies(x[["group", "manufacturer"]], drop_first=True).astype(float)
    X[["age_scan", "sex_male"]] = x[["age_scan", "sex_male"]]
    r["p_manufacturer_adjusted"] = sm.OLS(x[k], sm.add_constant(X)).fit().pvalues.get("manufacturer_Siemens", np.nan)
    for v in ("GE", "Siemens"):
        xv = x[x.manufacturer == v]
        r[f"auc_all_bvftd_vs_ppd_{v}"] = auc(xv.bvftd, xv[k])
    vv = x.dropna(subset=["voxel_mm"])
    r["rho_voxel_mm"], r["p_voxel_mm"] = stats.spearmanr(vv[k], vv.voxel_mm)
    scan.append(r)
scan = pd.DataFrame(scan)
for col in ("PPD_p", "Sporadic bvFTD_p", "p_manufacturer_adjusted"):
    scan[f"{col}_holm"] = holm(scan[col])

# Patients misread by at least one metric
mis = base[["pid", "group", "gene", "psych_category", "ace3_or_conv", "sx_duration_scan"]
           + [f"correct_{m}" for m in METHODS]].copy()
mis["n_internal_correct"] = base[[f"correct_{k}" for k in INTERNAL_KEYS]].sum(axis=1)
mis = mis[mis[[f"correct_{k}" for k in ALL_KEYS]].sum(axis=1) < len(ALL_KEYS)]

outputs = {"table1": t1, "table1_dunn_pairwise": pd.concat(t1_pw, ignore_index=True),
           "table2": pd.DataFrame(t2), "table2_delong_omnibus": pd.DataFrame(t2_omni),
           "table2_delong_pairwise": pd.concat(t2_pw, ignore_index=True),
           "table3": pd.DataFrame(t3), "table3_cochran_q": pd.DataFrame(t3_q),
           "table_S3": pd.concat(s3, ignore_index=True), "controls_specificity": pd.DataFrame(ctl_spec),
           "table_S4": pd.DataFrame(s4), "table_S4_cochran_q": pd.DataFrame(s4_q),
           "table_S4_mcnemar": pd.concat(s4_pw, ignore_index=True), "correlations": corr, "adjusted_models": pd.DataFrame(adj),
           "table_S5": pd.DataFrame(s5), "scanner": scan, "misclassified_cases": mis}
for name, df in outputs.items():
    df.to_csv(f"{OUT}/{name}.csv", index=False)
with open(f"{OUT}/cut_points.json", "w") as f:
    f.write(json.dumps({LABELS[k]: v for k, v in cuts.items()}, indent=2))

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
for name in ("table2_delong_omnibus", "table3_cochran_q"):
    print(name)
    print(outputs[name].round(4).to_string(index=False))
print(outputs["table2"].pivot(index="metric", columns="comparison", values="auc").round(2))
print(outputs["table3"][["comparison", "method", "sens", "spec", "acc"]].round(2).to_string(index=False))
