from __future__ import annotations

import os
import time

import numpy as np

PICKS, REPOS = (0, 1, 2), (3, 4)


def scores_from_preds(P1, T1, P2, T2, lam_b=0.25, lam_k=1.0, gamma=0.95):
    r1 = P1[..., 1] - lam_b * P1[..., 2] - lam_k * P1[..., 3] - 0.01 * T1
    r2 = P2[..., 1] - lam_b * P2[..., 2] - lam_k * P2[..., 3] - 0.01 * T2
    S = r1.copy()
    for j, a in enumerate(REPOS):
        S[:, a] = r1[:, a] + gamma * np.clip(r2[:, j].max(1), 0.0, None)
    return S


def decide(S, theta, allow_skip=True):
    best = S.argmax(1)
    if allow_skip:
        best = np.where(S.max(1) < theta, 5, best)
    return best


def _heads(model, h1):
    import torch
    lb, lc = model.heads(h1)
    return torch.sigmoid(lb.float()), lc.float()[:, 0] * 10.0


def predict_from_h(model, h):
    import torch
    B, dev = h.shape[0], h.device
    P1 = torch.zeros(B, 5, 5, device=dev)
    T1 = torch.zeros(B, 5, device=dev)
    P2 = torch.zeros(B, 2, 3, 5, device=dev)
    T2 = torch.zeros(B, 2, 3, device=dev)
    for a in range(5):
        h1 = model.step(h, torch.full((B,), a, device=dev, dtype=torch.long))
        P1[:, a], T1[:, a] = _heads(model, h1)
        if a in REPOS:
            j = REPOS.index(a)
            for k, a2 in enumerate(PICKS):
                h2 = model.step(h1, torch.full((B,), a2, device=dev, dtype=torch.long))
                P2[:, j, k], T2[:, j, k] = _heads(model, h2)
    return [x.cpu().numpy() for x in (P1, T1, P2, T2)]


def predict_all(model, meta, arrs, idx, dev, prefix="pre", bs=256):
    import torch
    from owsim.model import prep_images
    out = [[], [], [], []]
    mean, std = meta["state_mean_t"], meta["state_std_t"]
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = np.asarray(idx[i:i + bs])
            T = lambda k, dt=None: torch.as_tensor(np.array(arrs[f"{prefix}_{k}"][j]), device=dev, dtype=dt)
            g, c = prep_images(model, T("g_rgb"), T("g_dep", torch.float32), T("c_rgb"),
                               T("c_dep", torch.float32), T("uv", torch.float32))
            s = (T("state", torch.float32) - mean) / std
            h = model.encode(g, c, s)
            for o, x in zip(out, predict_from_h(model, h)):
                o.append(x)
    return [np.concatenate(o) for o in out]


class WMPolicy:

    def __init__(self, run_dir, device, calibrated=True, gamma=0.95, lam_b=0.25, lam_k=1.0, theta=None,
                 name="wm"):
        from owsim.model import load_run
        self.model, self.meta = load_run(run_dir, device, calibrated=calibrated)
        if self.model.ensemble != 1 or self.model.use_vjepa:
            raise ValueError("WMPolicy supports the single-head models only")
        self.device, self.gamma, self.lam_b, self.lam_k = device, float(gamma), float(lam_b), float(lam_k)
        self.theta = float(self.meta.get("policy", {}).get("theta", 0.0) if theta is None else theta)
        self.name = name
        self.latency_ms = []

    def decide(self, picker, obs):
        import torch
        from owsim.model import prep_images
        from owsim.decision_picker import N_ACTIONS
        t0 = time.perf_counter()
        dev = self.device
        t = lambda x, dt=None: torch.as_tensor(np.array(x)[None], device=dev, dtype=dt)
        with torch.no_grad():
            g, c = prep_images(self.model, t(obs["g_rgb"]), t(obs["g_dep"], torch.float32),
                               t(obs["c_rgb"]), t(obs["c_dep"], torch.float32), t(obs["uv"], torch.float32))
            s = (t(obs["state"], torch.float32) - self.meta["state_mean_t"]) / self.meta["state_std_t"]
            h = self.model.encode(g, c, s)
            P1, T1, P2, T2 = predict_from_h(self.model, h)
        S = scores_from_preds(P1, T1, P2, T2, self.lam_b, self.lam_k, self.gamma)[0]
        self.latency_ms.append(1e3 * (time.perf_counter() - t0))
        a = int(decide(S[None], self.theta)[0])
        sc = np.full(N_ACTIONS, np.nan, dtype=np.float32)
        sc[:5] = S
        return a, dict(p=1.0, scores=sc)


def run_dir_of(name):
    from owsim.common import RESULTS
    if name.startswith("nodyn_s"):
        return os.path.join(RESULTS, "revision2", "nodyn", "root", "runs", "full_s" + name[len("nodyn_s"):])
    return os.path.join(RESULTS, "runs", name)
