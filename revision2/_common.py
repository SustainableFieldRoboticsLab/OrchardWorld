from __future__ import annotations

import os
import time

import numpy as np

from owsim.common import RESULTS, rdir, logger, write_json, read_json, device_name, load_config

EVAL_SEEDS = list(range(900000, 900016))
GRID = np.round(np.arange(-0.3, 0.41, 0.025), 3)
QUANTILES = [0.10, 0.35, 0.60, 0.85]
WEIGHTS = {"default": (0.25, 1.0), "wA": (0.5, 2.0), "wB": (0.1, 0.5)}
GAMMA = 0.95


SMOKE = bool(os.environ.get("OW_RV2_SMOKE"))


def r2dir(*parts):
    return rdir("revision2_smoke" if SMOKE else "revision2", *parts)


def flag(name):
    return os.path.join(r2dir("flags"), f"{name}.done")


def has_flag(name):
    return os.path.exists(flag(name))


def set_flag(name, info=None):
    write_json(flag(name), dict(t=time.time(), **(info or {})))


def wait_flags(names, log, poll=60):
    while not all(has_flag(n) for n in names):
        log(f"waiting for {[n for n in names if not has_flag(n)]}")
        time.sleep(poll)


def splits():
    from owsim.dataset import load
    from owsim.extras import _splits, _finite_rows
    table, arrs = load(os.path.join(RESULTS, "dataset"))
    arrs = dict(arrs)
    arrs["__action"] = table["action"].values.astype(np.int64)
    tr, va, te, va_all = (_finite_rows(arrs, x) for x in _splits(table))
    return table, arrs, tr, va, te, va_all


def cf_groups(ds_dir, n_branches=None):
    from owsim.dataset import load
    table, arrs = load(ds_dir)
    G = {}
    for i, (sh, e, g, k) in enumerate(zip(table["shard"], table["env"], table["cf_group"], table["cf_branch"])):
        if g >= 0:
            G.setdefault((int(sh), int(e), int(g)), {})[int(k)] = i
    if n_branches is not None:
        G = {k: v for k, v in G.items() if len(v) == n_branches}
    return table, arrs, sorted(G), G


def reward_cols(table, lam_b, lam_k):
    return (table["success"].values.astype(float) - lam_b * table["contact"].values.astype(float)
            - lam_k * table["damage"].values.astype(float) - 0.01 * table["tau"].values.astype(float))


def snips(actions, mu, reward, scores6, theta):
    from owsim.decision_picker import SKIP
    best = np.argmax(scores6, axis=1)
    best = np.where(scores6.max(1) < theta, SKIP, best)
    w = (best == actions) / np.maximum(mu, 1e-6)
    sw = float(w.sum())
    val = float(np.sum(w * reward) / max(sw, 1e-6))
    ess = sw * sw / float((w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0
    return val, ess


def select_theta(table_sub, scores5, reward=None, grid=GRID):
    S6 = np.concatenate([scores5, np.full((len(scores5), 1), -np.inf)], 1)
    r = table_sub["reward"].values if reward is None else reward
    a, mu = table_sub["action"].values, table_sub["behavior_p"].values
    vals = [snips(a, mu, r, S6, th) for th in grid]
    k = int(np.nanargmax([v[0] for v in vals]))
    return dict(theta=float(grid[k]), value=vals[k][0], ess=vals[k][1],
                curve=dict(theta=[float(g) for g in grid], value=[v[0] for v in vals]))


def sweep_thresholds(table_sub, scores5, qs=QUANTILES):
    first = table_sub["dec_idx"].values == 0
    m = scores5[first].max(1)
    return [float(np.round(np.quantile(m, q), 4)) for q in qs]


def run_jobs(jobs, make_runner, worker_id, token, log=None):
    from owsim.eval_control import claim, job_metrics
    from owsim.rollout import save_records
    log = log or logger(f"rv2 w{worker_id}")
    jdir, rdir_, cdir = r2dir("jobs"), r2dir("records"), r2dir(f"claims_{token}")
    while True:
        pending = 0
        ran = False
        for jb in jobs:
            res = os.path.join(jdir, jb["id"] + ".json")
            if os.path.exists(res) or os.path.exists(os.path.join(cdir, jb["id"] + ".claim")):
                continue
            if not all(has_flag(n) for n in jb.get("needs", ())):
                pending += 1
                continue
            if not claim(os.path.join(cdir, jb["id"] + ".claim")):
                continue
            ran = True
            log(f"job {jb['id']}")
            t0 = time.time()
            try:
                runner = make_runner(jb)
                records, summary = runner(jb)
            except Exception:
                import traceback
                log("job failed:\n" + traceback.format_exc())
                write_json(res, dict(job=jb, error="exception"))
                continue
            m = job_metrics(records, summary)
            save_records(os.path.join(rdir_, jb["id"] + ".npz"), records, summary)
            write_json(res, dict(job=jb, metrics=m, summary=summary))
            log(f"  -> harvest {m['harvest_success']:.1f}% contact {m['contact_rate']:.1f}% "
                f"damage {m['damage_rate']:.1f}% skip {m['skip_rate']:.1f}% repos {m['repos_rate']:.1f}% "
                f"fpm {m['throughput']:.3f} return {m['safe_return']:.3f} status {summary['status']} "
                f"({time.time() - t0:.0f}s)")
            break
        if not ran:
            if pending == 0:
                log("no jobs left for this worker")
                return
            time.sleep(60)


def nominal_spec(cfg, seed, **kw):
    from revision._common import nominal_spec as _ns
    if SMOKE:
        kw.setdefault("frames", 600)
    return _ns(cfg, seed, **kw)
