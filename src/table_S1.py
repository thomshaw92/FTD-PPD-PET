"""Table S1, clinical report performance, scanner vendor by group and the cohort summary (clinical_summary.json)."""
import json

import numpy as np
import pandas as pd
from scipy import special, stats

from common import (DERIVED, OUT, SEED, classification_summary, clinical, controls, dunn_test, f2, holm, kruskal,
                    median_iqr, miqr, pct_ci, pval, smd, whole)

GROUPS3 = ["Sporadic bvFTD", "C9orf72 bvFTD", "PPD"]
SHORT = {"Sporadic bvFTD": "Spor", "C9orf72 bvFTD": "C9", "PPD": "PPD"}


def fisher_rxc(table, n=20000):  # Monte Carlo p, as R's fisher.test(simulate.p.value = TRUE)
    table = np.asarray(table)
    if table.shape == (2, 2):
        return float(stats.fisher_exact(table)[1])
    # with fixed margins, a table is less probable the larger its sum of log(cell!)
    obs = special.gammaln(table + 1).sum()
    rows = np.repeat(np.arange(table.shape[0]), table.sum(1))
    cols = np.repeat(np.arange(table.shape[1]), table.sum(0))
    rng = np.random.default_rng(SEED)
    cnt = 0
    for _ in range(n):
        t = np.zeros_like(table)
        np.add.at(t, (rows, rng.permutation(cols)), 1)
        cnt += special.gammaln(t + 1).sum() >= obs - 1e-7
    return (cnt + 1) / (n + 1)


def pairs_text(a, b, p):
    return "; ".join(f"{SHORT[x]} v {SHORT[y]} {pval(q)}" for x, y, q in zip(a, b, p))


d = clinical()
# patients with an analysable scan, as in the imaging statistics
have = set(pd.read_csv(f"{DERIVED}/metrics_patients.csv", usecols=["pid"]).pid)
missing = sorted(set(d.pid) - have)
if missing:
    print(f"{len(missing)} patient(s) without an analysable FDG-PET scan excluded: {', '.join(missing)}")
d = d[d.pid.isin(have)].copy()
ctrl = controls()
C = {"All bvFTD": d[d.bvftd == 1], "Sporadic bvFTD": d[d.group == "Sporadic bvFTD"],
     "C9orf72 bvFTD": d[d.group == "C9orf72 bvFTD"], "PPD": d[d.group == "PPD"]}
b, ppd, spor = C["All bvFTD"], C["PPD"], C["Sporadic bvFTD"]
three = d[d.group.isin(GROUPS3)]

# Table S1
pairs = [(GROUPS3[0], GROUPS3[1]), (GROUPS3[0], GROUPS3[2]), (GROUPS3[1], GROUPS3[2])]
sex_pw = []
for pr in pairs:
    t = three[three.group.isin(pr)]
    sex_pw.append(stats.fisher_exact(pd.crosstab(t.group, t.sex_male).values)[1])
rows = [{"Variable": "Sex, male, n (%)",
         **{k: f"{int(g.sex_male.sum())} ({whole(100 * g.sex_male.mean())}%)"
            for k, g in {**C, "Controls": ctrl}.items()},
         "Omnibus p (3 groups)": pval(fisher_rxc(pd.crosstab(three.group, three.sex_male).values)),
         "Pairwise (Holm)": pairs_text([a for a, _ in pairs], [c for _, c in pairs], holm(sex_pw)),
         "All bvFTD v PPD p": pval(stats.fisher_exact(pd.crosstab(d.bvftd, d.sex_male).values)[1])}]
for label, var, ctrl_var in [("Age at scan, years", "age_scan", "age_scan"),
                             ("Age at symptom onset, years", "age_onset", None),
                             ("Symptom duration at scan, years", "sx_duration_scan", None),
                             ("Family history (Goldman score, 1–5)", "goldman", None),
                             ("ACE-III, /100", "ace3_or_conv", None)]:
    dunn = dunn_test(three[var], three.group)
    rows.append({"Variable": label, **{k: miqr(*median_iqr(g[var])) for k, g in C.items()},
                 "Controls": miqr(*median_iqr(ctrl[ctrl_var])) if ctrl_var else "na",
                 "Omnibus p (3 groups)": pval(kruskal(three[var], three.group)[2]),
                 "Pairwise (Holm)": pairs_text(dunn.group_a, dunn.group_b, dunn.p_holm),
                 "All bvFTD v PPD p": pval(stats.mannwhitneyu(b[var].dropna(), ppd[var].dropna()).pvalue)})
t1 = pd.DataFrame(rows)
t1.to_csv(f"{OUT}/table_S1.csv", index=False)
notes = {"ace3_n": {k: int(g.ace3_or_conv.notna().sum()) for k, g in C.items()},
         "ace3_converted_n": {k: int(g.ace3_converted.sum()) for k, g in C.items()},
         "n": {k: len(g) for k, g in C.items()},
         "control_balance": {
             "age_smd": smd(b.age_scan, ctrl.age_scan),
             "sex_smd": smd(b.sex_male, ctrl.sex_male, binary=True),
             "age_p": stats.mannwhitneyu(b.age_scan, ctrl.age_scan).pvalue,
             "sex_p": stats.fisher_exact(pd.crosstab(np.r_[np.ones(len(b)), np.zeros(len(ctrl))],
                                                     np.r_[b.sex_male, ctrl.sex_male]).values)[1]}}

# Cohort description
tested = d[d.genetic_test.isin(["positive", "negative"])]
pos, neg = tested[tested.genetic_test == "positive"], tested[tested.genetic_test == "negative"]


def fh(g):
    return int(g.goldman.between(1, 3).sum())


cohort = {
    "n_total_patients": len(d), "n_bvftd": len(b), "n_sporadic": len(spor), "n_c9": len(C["C9orf72 bvFTD"]),
    "genes": b.gene.value_counts().to_dict(), "n_ppd": len(ppd),
    "sporadic_definite": int((spor.certainty == "definite").sum()),
    "sporadic_pathology": spor.pathology.dropna().tolist(),
    "sporadic_gene_negative": int((spor.genetic_test == "negative").sum()),
    "sporadic_untested": int((spor.genetic_test == "untested").sum()),
    "ppd_categories": ppd.psych_category.value_counts().to_dict(),
    "ppd_referrer_suspected": [int(ppd.referrer_suspected_bvftd.sum()), len(ppd)],
    "ppd_ibq_ge3": [int((ppd.ibq_behaviour_count >= 3).sum()), len(ppd)],
    "all_ibq_ge3": [int((d.ibq_behaviour_count >= 3).sum()), len(d)],
    "referrer_specialty": d.referrer.value_counts().to_dict(),
    "genetic_tested": len(tested), "genetic_positive": len(pos),
    "positive_goldman_1to3": [fh(pos), len(pos)], "negative_goldman_1to3": [fh(neg), len(neg)],
    "p_goldman_pos_vs_neg": stats.fisher_exact([[fh(pos), len(pos) - fh(pos)], [fh(neg), len(neg) - fh(neg)]])[1],
    "goldman_1to3_bvftd": [fh(b), len(b)], "goldman_1to3_ppd": [fh(ppd), len(ppd)],
    "goldman_1_ppd": int((ppd.goldman == 1).sum()),
    "bvftd_cognition_to_pet_months_median_iqr": [round(x, 1) for x in median_iqr(b.cog_to_pet_days.abs() / 30.4375)],
    "ibq_missing": d.loc[d.ibq_behaviour_count.isna(), "group"].value_counts().to_dict(),
    "mmse_only": int((d.ace3.isna() & d.mmse.notna()).sum()),
    "no_cognition": int((d.ace3.isna() & d.mmse.isna()).sum()),
    "sx_duration_negative_pids": d.loc[d.sx_duration_scan < 0, "pid"].tolist(),
}

# Clinical reports
rep = []
for name in ["All bvFTD", "Sporadic bvFTD", "C9orf72 bvFTD"]:
    sub = pd.concat([C[name], ppd])
    sub = sub[sub.report_available == 1]
    sub = sub.assign(report_either=((sub.report_concludes_ftd == 1) | (sub.report_focal_ft_hypo == 1)).astype(int))
    for item, col in [("Report concludes FTD", "report_concludes_ftd"),
                      ("Report describes focal frontotemporal hypometabolism", "report_focal_ft_hypo"),
                      ("Report concludes FTD or describes focal frontotemporal hypometabolism", "report_either")]:
        s = classification_summary(sub.bvftd, sub[col] == 1)
        rep.append(dict(comparison=f"{name} vs PPD", readout=item, n_bvftd=int(sub.bvftd.sum()),
                        n_ppd=int((sub.bvftd == 0).sum()),
                        **{m: pct_ci(s[m], s[f"{m}_lo"], s[f"{m}_hi"]) for m in ("sens", "spec", "ppv", "npv", "acc")},
                        balanced_acc=f2((s["sens"] + s["spec"]) / 2)))
rep = pd.DataFrame(rep)
rep.to_csv(f"{OUT}/clinical_report_performance.csv", index=False)
sp, c9 = spor.query("report_available == 1"), C["C9orf72 bvFTD"].query("report_available == 1")
report = {"report_sensitivity_sporadic_vs_c9_fisher_p": stats.fisher_exact(
              [[int(sp.report_concludes_ftd.sum()), int((sp.report_concludes_ftd == 0).sum())],
               [int(c9.report_concludes_ftd.sum()), int((c9.report_concludes_ftd == 0).sum())]])[1],
          "report_software": d.report_software.value_counts().to_dict(),
          "reports_missing": d.loc[d.report_available == 0, "group"].value_counts().to_dict()}

# Scanner vendor by group
vend = pd.crosstab(d.group, d.manufacturer, margins=True)
vend.to_csv(f"{OUT}/scanner_vendor_by_group.csv")
t = three.dropna(subset=["manufacturer"])
scanner = {"vendor_by_group_p": fisher_rxc(pd.crosstab(t.group, t.manufacturer).values),
           "manufacturer_missing": int(d.manufacturer.isna().sum()), "n_models": int(d.scanner_model.nunique()),
           "control_sites": ctrl.get("site", pd.Series(dtype=str)).value_counts().to_dict()}

summary = {"table1_notes": notes, "cohort": cohort, "report": report, "scanner": scanner}
with open(f"{OUT}/clinical_summary.json", "w") as f:
    f.write(json.dumps(summary, indent=2, default=float))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(t1.to_string(index=False))
print(rep.to_string(index=False))
print(vend)
print(json.dumps(summary, indent=1, default=float))
