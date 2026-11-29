from __future__ import annotations

import os
import pickle
import time

import numpy as np

from owsim.common import RESULTS, logger, write_json, read_json
from revision2._common import r2dir
from revision2.models import PICKS, REPOS

HEADS = ["detach", "success", "contact", "damage", "visible_after"]
PICK_ONLY = [True, True, False, False, False]
HGB = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
           early_stopping=True, validation_fraction=0.1, random_state=0)


def _onehot(a, n=5):
    X = np.zeros((len(a), n), dtype=np.float32)
    ok = (a >= 0) & (a < n)
    X[np.nonzero(ok)[0], a[ok]] = 1.0
    return X


def feats1(S, a):
    return np.concatenate([S, _onehot(a)], 1)


def feats2(S, a1, a2):
    return np.concatenate([S, _onehot(a1), _onehot(a2)], 1)


def _fit_heads(X, Y, heads):
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = {}
    for k, h in enumerate(heads):
        y = Y[:, k]
        if len(np.unique(y)) < 2:
            out[h] = float(y.mean())
            continue
        pos = float(y.mean())
        sw = np.where(y > 0.5, 0.5 / pos, 0.5 / (1.0 - pos))
        out[h] = HistGradientBoostingClassifier(**HGB).fit(X, y, sample_weight=sw)
    return out


def _fit_tau(X, t):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=0).fit(X, t)


def _proba(m, X):
    return np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]


class GBMModel:
    def __init__(self, one, tau1, two, tau2, calib=None):
        self.one, self.tau1, self.two, self.tau2 = one, tau1, two, tau2
        self.calib = calib

    def _cal(self, p, k):
        if self.calib is None:
            return p
        a, b = self.calib
        p = np.clip(p, 1e-5, 1 - 1e-5)
        return 1.0 / (1.0 + np.exp(-(a[k] * np.log(p / (1 - p)) + b[k])))

    def predict(self, S):
        n = len(S)
        A1 = np.tile(np.arange(5), n)
        X1 = feats1(np.repeat(S, 5, axis=0), A1)
        P1 = np.full((n, 5, 5), np.nan)
        for k, h in enumerate(HEADS):
            P1[:, :, k] = self._cal(_proba(self.one[h], X1), k).reshape(n, 5)
        T1 = self.tau1.predict(X1).reshape(n, 5)
        a1 = np.repeat(np.array(REPOS), 3)
        a2 = np.tile(np.array(PICKS), 2)
        X2 = feats2(np.repeat(S, 6, axis=0), np.tile(a1, n), np.tile(a2, n))
        P2 = np.full((n, 2, 3, 5), np.nan)
        for k, h in enumerate(HEADS):
            if h in self.two:
                P2[..., k] = self._cal(_proba(self.two[h], X2), k).reshape(n, 2, 3)
        T2 = self.tau2.predict(X2).reshape(n, 2, 3)
        return P1, T1, P2, T2


def load_model(calibrated=True):
    with open(os.path.join(r2dir("gbm"), "models.pkl"), "rb") as f:
        d = pickle.load(f)
    return GBMModel(d["one"], d["tau1"], d["two"], d["tau2"], (d["a"], d["b"]) if calibrated else None)


def fit(args=None):
    from sklearn.linear_model import LogisticRegression
    from owsim.eval_offline import binary_metrics, outcome_metrics
    from revision2._common import splits
    log = logger("gbm fit")
    out = r2dir("gbm")
    table, arrs, tr, va, te, va_all = splits()
    Sall = np.asarray(arrs["pre_state"], dtype=np.float64)
    act = table["action"].values.astype(int)
    Y = np.stack([table[h].values for h in HEADS], 1).astype(int)
    tau = table["tau"].values.astype(float)
    t0 = time.time()
    X1 = feats1(Sall[tr], act[tr])
    one = _fit_heads(X1, Y[tr], HEADS)
    tau1 = _fit_tau(X1, tau[tr])
    t_one = time.time() - t0
    nxt = table["next_idx"].values.astype(int)
    trs = set(tr.tolist())
    pairs = np.array([(i, nxt[i]) for i in tr if nxt[i] >= 0 and nxt[i] in trs and act[nxt[i]] in PICKS])
    t0 = time.time()
    X2 = feats2(Sall[pairs[:, 0]], act[pairs[:, 0]], act[pairs[:, 1]])
    two = _fit_heads(X2, Y[pairs[:, 1]][:, 1:4], HEADS[1:4])
    tau2 = _fit_tau(X2, tau[pairs[:, 1]])
    t_two = time.time() - t0
    n_rep = int(np.isin(act[pairs[:, 0]], REPOS).sum())
    log(f"one-step on {len(tr)} rows ({t_one:.0f}s); two-step on {len(pairs)} pairs, {n_rep} after a "
        f"reposition ({t_two:.0f}s)")
    raw = GBMModel(one, tau1, two, tau2, None)
    pick = np.isin(act, PICKS)
    Pv = np.stack([_proba(one[h], feats1(Sall[va], act[va])) for h in HEADS], 1)
    Pt = np.stack([_proba(one[h], feats1(Sall[te], act[te])) for h in HEADS], 1)
    a, b = np.ones(5), np.zeros(5)
    before, after = {}, {}
    for k, h in enumerate(HEADS):
        mv = pick[va] if PICK_ONLY[k] else np.ones(len(va), bool)
        mt = pick[te] if PICK_ONLY[k] else np.ones(len(te), bool)
        lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
        y = Y[va][mv, k]
        if len(np.unique(y)) == 2:
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg(Pv[mv, k])[:, None], y)
            a[k], b[k] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        before[h] = binary_metrics(Y[te][mt, k], Pt[mt, k])
        after[h] = binary_metrics(Y[te][mt, k], 1 / (1 + np.exp(-(a[k] * lg(Pt[mt, k]) + b[k]))))
    with open(os.path.join(out, "models.pkl"), "wb") as f:
        pickle.dump(dict(one=one, tau1=tau1, two=two, tau2=tau2, a=a, b=b), f)
    size_mb = os.path.getsize(os.path.join(out, "models.pkl")) / 1e6
    m_off = outcome_metrics(table.iloc[te], Pt)
    cal = GBMModel(one, tau1, two, tau2, (a, b))
    s1 = Sall[te[:1]]
    for _ in range(3):
        cal.predict(s1)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        cal.predict(s1)
        ts.append(1e3 * (time.perf_counter() - t0))
    res = dict(n_train=int(len(tr)), n_pairs=int(len(pairs)), n_pairs_after_repos=n_rep,
               fit_s_one=t_one, fit_s_two=t_two, model_mb=size_mb, latency_ms_cpu=float(np.median(ts)),
               calib=dict(a=a.tolist(), b=b.tolist()), before=before, after=after,
               offline_test=dict(detach_auroc=m_off["detach"]["auroc"], success_ap=m_off["success"]["ap"],
                                 contact_auroc=m_off["contact"]["auroc"], damage_auroc=m_off["damage"]["auroc"],
                                 damage_ap=m_off["damage"]["ap"], ece_mean=m_off["ece_mean"]))
    write_json(os.path.join(out, "fit.json"), res)
    log(f"offline test: detAUC {m_off['detach']['auroc']:.3f} succAP {m_off['success']['ap']:.3f} "
        f"contactAUC {m_off['contact']['auroc']:.3f} damageAUC {m_off['damage']['auroc']:.3f} "
        f"(expected from revision/e0 A5: 0.728 / 0.459 / 0.771); {size_mb:.1f} MB, "
        f"{res['latency_ms_cpu']:.1f} ms per decision")
    return res


class GBMPolicy:

    def __init__(self, gamma=0.95, theta=0.0, lam_b=0.25, lam_k=1.0, name="gbm"):
        self.m = load_model(calibrated=True)
        self.gamma, self.theta, self.lam_b, self.lam_k = float(gamma), float(theta), float(lam_b), float(lam_k)
        self.name = name
        self.latency_ms = []

    def decide(self, picker, obs):
        from owsim.decision_picker import N_ACTIONS
        from revision2.models import scores_from_preds, decide
        t0 = time.perf_counter()
        P1, T1, P2, T2 = self.m.predict(np.asarray(obs["state"], dtype=np.float64)[None])
        S = scores_from_preds(P1, T1, P2, T2, self.lam_b, self.lam_k, self.gamma)[0]
        self.latency_ms.append(1e3 * (time.perf_counter() - t0))
        a = int(decide(S[None], self.theta)[0])
        sc = np.full(N_ACTIONS, np.nan, dtype=np.float32)
        sc[:5] = S
        return a, dict(p=1.0, scores=sc)


if __name__ == "__main__":
    fit()
