"""Shared paths, constants, colours, data loading, statistics and formatting."""
import itertools
import math
import os

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA", os.path.join(ROOT, "data"))
RES = os.environ.get("RESOURCES", os.path.join(ROOT, "resources"))
OUT = os.environ.get("OUT", os.path.join(ROOT, "output"))
DERIVED = os.path.join(DATA, "derived")
BRAIN_MASK = f"{RES}/brain_mask.nii.gz"
os.makedirs(OUT, exist_ok=True)

SEED = 20261123
N_BOOT = 4000
MILD_ACE3 = 60  # mild bvFTD: ACE-III >= 60
MIN_PARCEL_VOXELS = 10
PONSMID_RADIUS_MM = 6
HN_ITERATIONS = 10

FT_STEMS = ["Frontal_Sup_2", "Frontal_Mid_2", "Frontal_Inf_Oper", "Frontal_Inf_Tri", "Frontal_Inf_Orb_2",
            "Frontal_Sup_Medial", "Frontal_Med_Orb", "OFCant", "OFCmed", "OFClat", "OFCpost", "Rectus",
            "Olfactory", "Supp_Motor_Area", "Temporal_Sup", "Temporal_Mid", "Temporal_Inf",
            "Temporal_Pole_Sup", "Temporal_Pole_Mid", "Heschl"]
FT_REGIONS = [f"{r}_{h}" for r in FT_STEMS for h in ("L", "R")]  # 40 AAL3v1 parcels (Table S2)
CEREBELLUM_PREFIXES = ("Cerebellum_", "Vermis_")  # 26 AAL3v1 parcels

INTERNAL = {"ft_wholebrain": "whole_brain", "ft_restofbrain": "rest_of_brain", "ft_cerebellum": "cerebellum",
            "ft_brainstem": "brainstem", "ft_pons": "pons", "ft_midpons": "midpons",
            "ft_refcluster": "ftld_ref_cluster"}
LABELS = {"ft_wholebrain": "ft/whole brain", "ft_restofbrain": "ft/rest of brain", "ft_cerebellum": "ft/cerebellum",
          "ft_brainstem": "ft/brainstem", "ft_pons": "ft/pons", "ft_midpons": "ft/mid-pons",
          "ft_refcluster": "ft/FTLD reference cluster", "ft_hn": "Histogram normalisation",
          "ft_windex": "Frontotemporal w-index"}
INTERNAL_KEYS = list(INTERNAL)
EXTERNAL_KEYS = ["ft_hn", "ft_windex"]
ALL_KEYS = INTERNAL_KEYS + EXTERNAL_KEYS
CONTROL_KEYS = INTERNAL_KEYS  # HN and the w-index are both referenced to the controls, so not computed for them
REPORT_KEYS = {"report_concludes_ftd": "Clinical report: FTD concluded",
               "report_focal_ft_hypo": "Clinical report: focal frontotemporal hypometabolism"}

GROUP_COLOURS = {"Sporadic bvFTD": "#c0392b", "C9orf72 bvFTD": "#e8913a", "PPD": "#2c6fad", "Controls": "#4d4d4d"}
GROUP_SHORT = {"Sporadic bvFTD": "Spor.", "C9orf72 bvFTD": "C9", "PPD": "PPD", "Controls": "Ctrl"}
METRIC_COLOURS = {"ft_wholebrain": "#0072b2", "ft_restofbrain": "#7f7f7f", "ft_cerebellum": "#009e73",
                  "ft_brainstem": "#e69f00", "ft_pons": "#8172b2", "ft_midpons": "#8c564b",
                  "ft_refcluster": "#cc79a7", "ft_hn": "#d55e00", "ft_windex": "#bcbd22"}


def style():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def clinical():
    d = pd.read_csv(f"{DERIVED}/clinical.csv")
    conv = pd.read_csv(os.path.join(ROOT, "src", "mmse_to_ace3.csv")).set_index("mmse")["ace3"]
    m = d.ace3.isna() & d.mmse.notna()
    d["ace3_or_conv"] = d.ace3
    d.loc[m, "ace3_or_conv"] = d.loc[m, "mmse"].round().map(conv)
    d["ace3_converted"] = m.astype(int)
    return d


def controls():
    c = pd.read_csv(f"{DATA}/controls.csv", dtype={"control_id": str, "subject": str})
    c = c.rename(columns={"subject": "control_id", "age": "age_scan", "male": "sex_male", "SITE": "site",
                          "scan_date": "fdg_date"})
    c["control_id"] = c.control_id.str.strip()
    return c


def ratios(reg):
    out = pd.DataFrame({"pid": reg.pid})
    for k, ref in INTERNAL.items():
        # ft/rest of brain is voxelwise on both sides; the others use the composite of regional means
        out[k] = (reg.ft_vox_mean if k == "ft_restofbrain" else reg.ft_composite) / reg[f"ref_{ref}"]
    if "hn_factor" in reg:
        out["ft_hn"] = reg.ft_composite / reg.hn_factor
    return out


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def wilson_ci(k, n):
    return (np.nan, np.nan) if n == 0 else proportion_confint(k, n, method="wilson")


def smd(a, b, binary=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if binary:
        pa, pb = a.mean(), b.mean()
        sd = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
        return (pa - pb) / sd if sd > 0 else 0.0
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


# y is 1 for bvFTD; lower scores indicate disease
def auc(y, score):
    y, s = np.asarray(y).astype(int), -np.asarray(score, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def bootstrap_auc_ci(y, score, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y).astype(int), np.asarray(score, float)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        vals[b] = auc(y[idx], s[idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return lo, hi


def delong_cov(y, score_matrix):  # score_matrix is (metrics, subjects)
    y = np.asarray(y).astype(int)
    scores = -np.asarray(score_matrix, float)
    X, Y = scores[:, y == 1], scores[:, y == 0]
    k, m = X.shape
    n = Y.shape[1]
    V10, V01 = np.empty((k, m)), np.empty((k, n))
    for r in range(k):
        cmp = (X[r][:, None] > Y[r][None, :]).astype(float) + 0.5 * (X[r][:, None] == Y[r][None, :])
        V10[r], V01[r] = cmp.mean(axis=1), cmp.mean(axis=0)
    S10 = np.atleast_2d(np.cov(V10)) if k > 1 else np.array([[V10.var(ddof=1)]])
    S01 = np.atleast_2d(np.cov(V01)) if k > 1 else np.array([[V01.var(ddof=1)]])
    return V10.mean(axis=1), S10 / m + S01 / n


def delong_omnibus(y, score_matrix):
    aucs, S = delong_cov(y, score_matrix)
    k = len(aucs)
    L = np.zeros((k - 1, k))
    for i in range(k - 1):
        L[i, i], L[i, i + 1] = 1, -1
    d, V = L @ aucs, L @ S @ L.T
    chi2 = float(d @ np.linalg.pinv(V) @ d)
    df = np.linalg.matrix_rank(V)
    return chi2, df, float(stats.chi2.sf(chi2, df))


def delong_pairwise(y, score_matrix, names):
    aucs, S = delong_cov(y, score_matrix)
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        var = S[i, i] + S[j, j] - 2 * S[i, j]
        z = (aucs[i] - aucs[j]) / np.sqrt(var) if var > 0 else 0.0
        rows.append(dict(metric_a=names[i], metric_b=names[j], auc_a=aucs[i], auc_b=aucs[j],
                         diff=aucs[i] - aucs[j], z=z, p=2 * stats.norm.sf(abs(z))))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def youden_threshold(y, score):
    y, s = np.asarray(y).astype(int), np.asarray(score, float)
    u = np.unique(s)
    if len(u) < 2:
        return u[0]
    cuts = (u[:-1] + u[1:]) / 2
    best, best_j = cuts[0], -np.inf
    for c in cuts:
        pred = s < c
        j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        if j > best_j:
            best, best_j = c, j
    return float(best)


def loocv_predictions(y, score):
    y, s = np.asarray(y).astype(int), np.asarray(score, float)
    pred = np.empty(len(y), dtype=bool)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = s[i] < youden_threshold(y[m], s[m])
    return pred


def classification_summary(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(bool)
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    tn, fp = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    out = dict(tp=tp, fn=fn, tn=tn, fp=fp)
    for name, k, n in [("sens", tp, tp + fn), ("spec", tn, tn + fp), ("ppv", tp, tp + fp),
                       ("npv", tn, tn + fn), ("acc", tp + tn, tp + tn + fp + fn)]:
        out[name] = k / n if n else np.nan
        out[name + "_lo"], out[name + "_hi"] = wilson_ci(k, n)
        out[name + "_k"], out[name + "_n"] = k, n
    return out


def cochran_q(correct):  # correct is (subjects, methods)
    X = np.asarray(correct, float)
    if (X.min(axis=1) == X.max(axis=1)).all():
        return 0.0, X.shape[1] - 1, 1.0
    r = cochrans_q(X)  # by name: statsmodels 0.14 returns an object that does not unpack
    return float(r.statistic), int(r.df), float(r.pvalue)


def accuracy_pairwise(correct):
    rows = []
    for a, b in itertools.combinations(correct.columns, 2):
        n01, n10 = int((correct[a] & ~correct[b]).sum()), int((~correct[a] & correct[b]).sum())
        p = 1.0 if n01 + n10 == 0 else float(mcnemar([[0, n01], [n10, 0]], exact=True).pvalue)
        rows.append(dict(method_a=a, method_b=b, acc_a=correct[a].mean(), acc_b=correct[b].mean(),
                         a_right_b_wrong=n01, a_wrong_b_right=n10, p=p))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def kruskal(values, groups):
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    arrays = [g.v.values for _, g in d.groupby("g")]
    h, p = stats.kruskal(*arrays)
    return float(h), len(arrays) - 1, float(p)


def dunn_test(values, groups):
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    N = len(d)
    d["r"] = stats.rankdata(d.v)
    _, counts = np.unique(d.v, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (N - 1))
    g = d.groupby("g").r.agg(["mean", "size"])
    rows = []
    for a, b in itertools.combinations(g.index, 2):
        (ra, na), (rb, nb) = g.loc[a], g.loc[b]
        z = (ra - rb) / np.sqrt((N * (N + 1) / 12 - tie) * (1 / na + 1 / nb))
        rows.append(dict(group_a=a, group_b=b, z=z, p=2 * stats.norm.sf(abs(z))))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def median_iqr(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return (np.nan,) * 3 if len(x) == 0 else (x.median(), x.quantile(0.25), x.quantile(0.75))


def whole(x):  # half up: 52.5 -> 53; round(x, 9) first clears floating-point noise
    return math.floor(round(x, 9) + 0.5)


def f2(x):
    return "na" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def miqr(m, lo, hi):
    return "na" if np.isnan(m) else f"{m:.2f} ({lo:.2f}–{hi:.2f})"


def pct_ci(p, lo, hi):
    return "na" if np.isnan(p) else f"{whole(100 * p)}% ({whole(100 * lo)}–{whole(100 * hi)})"


def pval(p):
    if p is None or np.isnan(p):
        return "na"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
