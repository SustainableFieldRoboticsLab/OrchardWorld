from __future__ import annotations

import argparse
import json
import os

import numpy as np

from owsim.common import RESULTS, load_config, logger, read_json, device_name
from revision2._common import EVAL_SEEDS, WEIGHTS, GAMMA, SMOKE, r2dir, run_jobs, nominal_spec

COLLECT_NAN = [100073, 100343, 100008, 100284, 100286, 100156, 100201, 100050]


def build_jobs():
    J = []
    for s in EVAL_SEEDS:
        J.append(dict(id=f"rv2__nolook__{s}", group="nolook", seed=s))
    for s, mode, rep in [(900009, "idle", 0), (900009, "idle", 1), (900011, "idle", 0), (900000, "idle", 0),
                         (900009, "skip", 0), (900011, "skip", 0)]:
        J.append(dict(id=f"rv2__{mode}__{s}__r{rep}", group="idle", mode=mode, seed=s))
    for s in COLLECT_NAN:
        J.append(dict(id=f"rv2__idle_collect__{s}", group="idle", mode="idle", seed=s, collect=True))
    for g in ("gbm2_val", "gbm1_val"):
        J += [dict(id=f"rv2__{g}__{s}", group=g, seed=s, needs=["prep_fast"]) for s in EVAL_SEEDS]
    J += [dict(id=f"rv2__nodyn__{s}", group="nodyn", seed=s, needs=["prep_nodyn"]) for s in EVAL_SEEDS]
    J += [dict(id=f"rv2__wmcal_rep__{s}", group="wmcal_rep", seed=s) for s in EVAL_SEEDS]
    for g in ("wm_wA", "wm_wB", "rs_wA", "rs_wB"):
        J += [dict(id=f"rv2__{g}__{s}", group=g, seed=s, needs=["prep_fast"]) for s in EVAL_SEEDS]
    for q in range(4):
        for g in ("wmcal", "gbm2"):
            J += [dict(id=f"rv2__{g}_q{q}__{s}", group=f"{g}_q{q}", sweep=g, q=q, seed=s, needs=["prep_fast"])
                  for s in EVAL_SEEDS]
    return J


class _Idle:

    def __init__(self, env):
        self.env, self.act, self.done = env, None, False
        self.n_targets = self.n_decisions = self.n_approach_fail = self.n_phantom = 0

    def update(self):
        pass


class _AlwaysSkip:
    name = "always_skip"

    def decide(self, picker, obs):
        from owsim.decision_picker import SKIP
        return SKIP, dict(p=1.0)


def _thresholds():
    th = read_json(os.path.join(r2dir(), "thresholds.json"), {})
    th.update(read_json(os.path.join(r2dir(), "thresholds_nodyn.json"), {}))
    return th


class Runners:

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.dev = "cuda" if device_name() == "cuda" else "cpu"
        self.cache = {}

    def policy(self, jb):
        g = jb["group"]
        key = g if "sweep" not in jb else f"{jb['sweep']}"
        if key in self.cache:
            pol = self.cache[key]
        else:
            pol = self._build(jb)
            self.cache[key] = pol
        if "sweep" in jb:
            pol.theta = float(_thresholds()["wm_cal" if jb["sweep"] == "wmcal" else "gbm2"]["sweep"][jb["q"]])
        pol.latency_ms = []
        return pol

    def _build(self, jb):
        from revision2.models import WMPolicy, run_dir_of
        from revision2.gbm import GBMPolicy
        g = jb["group"]
        th = _thresholds()
        paper_theta = float(read_json(os.path.join(RESULTS, "runs", "full_s0", "policy_cal.json"))["theta"])
        if g == "nolook":
            return WMPolicy(run_dir_of("full_s0"), self.dev, calibrated=True, gamma=0.0, theta=paper_theta,
                            name="wm_cal_nolook")
        if g in ("gbm2_val", "gbm1_val"):
            k = g[:4]
            return GBMPolicy(gamma=th[k]["gamma"], theta=th[k]["theta"], name=g)
        if g == "wmcal_rep":
            return WMPolicy(run_dir_of("full_s0"), self.dev, calibrated=True, gamma=GAMMA, theta=paper_theta,
                            name="wm_cal_rep")
        if g == "nodyn":
            return WMPolicy(run_dir_of("nodyn_s0"), self.dev, calibrated=True, gamma=0.0,
                            theta=th["nodyn_s0"]["theta"], name="nodyn_cal")
        if g in ("wm_wA", "wm_wB"):
            lb, lk = WEIGHTS[g[3:]]
            return WMPolicy(run_dir_of("full_s0"), self.dev, calibrated=True, gamma=GAMMA, lam_b=lb, lam_k=lk,
                            theta=th[f"wm_cal_{g[3:]}"]["theta"], name=g)
        if g in ("rs_wA", "rs_wB"):
            return SelectiveWeighted(*WEIGHTS[g[3:]], theta=th[f"rs_{g[3:]}"]["theta"], name=g)
        if jb.get("sweep") == "wmcal":
            return WMPolicy(run_dir_of("full_s0"), self.dev, calibrated=True, gamma=GAMMA, theta=paper_theta,
                            name="wm_cal_sweep")
        if jb.get("sweep") == "gbm2":
            return GBMPolicy(gamma=GAMMA, theta=0.0, name="gbm2_sweep")
        raise ValueError(g)

    def runner(self, jb):
        from owsim.rollout import run_batch
        cfg = self.cfg
        if jb["group"] == "idle":
            if jb.get("collect"):
                spec = dict(read_json(os.path.join(RESULTS, "collect", "shards", f"b{jb['seed']}.json"))["spec"])
                spec["device"] = device_name()
                if SMOKE:
                    spec["frames"] = 600
            else:
                spec = nominal_spec(cfg, jb["seed"])
            if jb["mode"] == "idle":
                return lambda j: run_batch(spec, None, log=self.log, deadline=None, keep_obs=0,
                                           picker_factory=lambda B, e, sink, ik, rng: _Idle(e))
            return lambda j: run_batch(spec, _AlwaysSkip(), log=self.log, deadline=None, keep_obs=0)
        pol = self.policy(jb)

        def run(j):
            records, summary = run_batch(nominal_spec(cfg, j["seed"]), pol, log=self.log, deadline=None,
                                         keep_obs=0)
            summary["theta_used"] = float(pol.theta)
            summary["controller"] = pol.name
            return records, summary
        return run


class SelectiveWeighted:

    def __init__(self, lam_b, lam_k, theta, name):
        from owsim.policies import ReactiveSelect
        self.base = ReactiveSelect(os.path.join(RESULTS, "extras", "reactive_select.json"), theta=theta)
        self.lam_b, self.lam_k, self.theta, self.name = float(lam_b), float(lam_k), float(theta), name
        self.latency_ms = []

    def decide(self, picker, obs):
        from owsim.decision_picker import N_ACTIONS, SKIP
        b = self.base
        x = (np.asarray(obs["state"], float)[b.cols] - b.mu) / b.sd
        p = {k: 1.0 / (1.0 + np.exp(-(x @ w + bb))) for k, (w, bb) in b.coef.items()}
        sc = p["success"] - self.lam_b * p["contact"] - self.lam_k * p["damage"] - 0.01 * b.tau
        scores = np.full(N_ACTIONS, np.nan, dtype=np.float32)
        scores[0] = sc
        return (0 if sc >= self.theta else SKIP), dict(p=1.0, scores=scores)


def worker(args):
    cfg = load_config(args.config)
    log = logger(f"rv2 cl w{args.worker_id}")
    R = Runners(cfg, log)
    run_jobs(build_jobs(), R.runner, args.worker_id, args.run_token, log)


def smoke(args):
    if not SMOKE:
        raise SystemExit("set OW_RV2_SMOKE=1 for the smoke test")
    cfg = load_config(args.config)
    log = logger("rv2 cl smoke")
    R = Runners(cfg, log)
    seen, jobs = set(), []
    for jb in build_jobs():
        g = jb["group"].split("_q")[0] + jb.get("mode", "") + ("c" if jb.get("collect") else "")
        if g in seen or g == "nodyn":
            continue
        seen.add(g)
        jobs.append(dict(jb, needs=[]))
    run_jobs(jobs, R.runner, 0, "smoke", log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["list", "worker", "smoke"])
    ap.add_argument("--config", default="full")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--run-token", default="local")
    args = ap.parse_args()
    if args.mode == "list":
        from collections import Counter
        J = build_jobs()
        print(len(J), "jobs:", dict(Counter(j["group"].split("_q")[0] if "_q" in j["group"] else j["group"]
                                            for j in J)))
    elif args.mode == "smoke":
        smoke(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
