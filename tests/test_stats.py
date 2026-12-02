"""Tests for the statistics in src/common.py."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (auc, classification_summary, cochran_q, delong_cov, delong_omnibus, delong_pairwise, dunn_test,
                    holm, loocv_predictions, youden_threshold)

rng = np.random.default_rng(0)
n1, n0 = 40, 80
y = np.r_[np.ones(n1), np.zeros(n0)].astype(int)
base = np.r_[rng.normal(0.92, 0.03, n1), rng.normal(0.97, 0.02, n0)]
m1 = base + rng.normal(0, 0.005, n1 + n0)
m2 = base + rng.normal(0, 0.02, n1 + n0)
m3 = rng.normal(0, 1, n1 + n0)


def test_auc_matches_sklearn():
    assert np.isclose(auc(y, m1), roc_auc_score(y, -m1))


def test_omnibus_k2_equals_pairwise_z_squared():
    M = np.vstack([m1, m2])
    chi2, df, p = delong_omnibus(y, M)
    pw = delong_pairwise(y, M, ["a", "b"])
    assert df == 1
    assert np.isclose(chi2, pw.z.iloc[0] ** 2)
    assert np.isclose(p, pw.p.iloc[0])


def test_delong_variance_close_to_bootstrap():
    aucs, Sig = delong_cov(y, np.vstack([m2]))
    boots = []
    r = np.random.default_rng(1)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(2000):
        idx = np.r_[r.choice(i1, n1), r.choice(i0, n0)]
        boots.append(auc(y[idx], m2[idx]))
    assert abs(np.sqrt(Sig[0, 0]) - np.std(boots)) < 0.01


def test_cochran_k2_equals_mcnemar_chi2():
    a = rng.random(100) > 0.3
    b = rng.random(100) > 0.4
    q, df, _ = cochran_q(np.c_[a, b])
    n01 = (a & ~b).sum(); n10 = (~a & b).sum()
    assert np.isclose(q, (n01 - n10) ** 2 / (n01 + n10))


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_loocv_and_youden_direction():
    cut = youden_threshold(y, m1)
    assert 0.92 < cut < 0.97
    pred = loocv_predictions(y, m1)
    summ = classification_summary(y, pred)
    assert summ["acc"] > 0.8


def test_dunn_symmetry():
    v = pd.Series(np.r_[m1, m3[:20]])
    g = pd.Series(["a"] * n1 + ["b"] * n0 + ["c"] * 20)
    d = dunn_test(v, g)
    assert len(d) == 3 and (d.p_holm >= d.p).all()
