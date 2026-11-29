from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

from owsim.common import RESULTS, logger, write_json, read_json
from revision2._common import (r2dir, splits, cf_groups, select_theta, sweep_thresholds, reward_cols,
                               set_flag, has_flag, WEIGHTS, GAMMA)
from revision2.models import scores_from_preds

LIMIT = int(os.environ.get("OW_RV2_LIMIT", "0"))
WM_RUNS = ["full_s0", "full_s1", "full_s2", "no_action_s0", "no_action_s1", "no_action_s2",
           "rgbd_s0", "rgbd_s1", "rgbd_s2", "fullcf_s0", "fullcf_s1", "fullcf_s2"]
RS_GRID = np.round(np.arange(-0.6, 0.41, 0.025), 3)


def _lim(idx):
    return idx[:LIMIT] if LIMIT else idx


def dump_path(model, rowset):
    return os.path.join(r2dir("dumps"), f"{model}__{rowset}.npz")


def save_dump(model, rowset, idx, preds, **extra):
    P1, T1, P2, T2 = preds
    np.savez_compressed(dump_path(model, rowset), idx=np.asarray(idx), P1=P1, T1=T1, P2=P2, T2=T2, **extra)


def load_dump(model, rowset):
    d = np.load(dump_path(model, rowset))
    return d["idx"], (d["P1"], d["T1"], d["P2"], d["T2"])


def row_sets():
    table, arrs, tr, va, te, va_all = splits()
    sets = {"val": (table, arrs, _lim(va_all), "pre"), "test": (table, arrs, _lim(te), "pre")}
    cdir = os.path.join(RESULTS, "cf", "dataset")
    if os.path.exists(os.path.join(cdir, "table.csv")):
        ct, ca, keys, G = cf_groups(cdir, n_branches=7)
        sets["cf"] = (ct, ca, _lim(np.array([G[k][0] for k in keys])), "pre")
    return sets


def dump_wm(names, sets, log, calibrated_only=False):
    import torch
    from owsim.model import load_run
    from revision2.models import predict_all, run_dir_of
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in names:
        rd = run_dir_of(name)
        if not os.path.exists(os.path.join(rd, "best.pt")):
            log(f"skip {name}: no checkpoint")
            continue
        for cal in ((True,) if calibrated_only else (False, True)):
            if cal and not os.path.exists(os.path.join(rd, "calib.json")):
                continue
            model, meta = load_run(rd, dev, calibrated=cal)
            key = name + ("_cal" if cal else "")
            for rs, (table, arrs, idx, prefix) in sets.items():
                if os.path.exists(dump_path(key, rs)):
                    continue
                save_dump(key, rs, idx, predict_all(model, meta, arrs, idx, dev, prefix=prefix))
            log(f"dumped {key} on {list(sets)}")
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def dump_gbm(sets, log):
    from revision2.gbm import load_model
    for cal in (False, True):
        m = load_model(calibrated=cal)
        key = "gbm" + ("_cal" if cal else "")
        for rs, (table, arrs, idx, prefix) in sets.items():
            S = np.asarray(arrs[f"{prefix}_state"][idx], dtype=np.float64)
            save_dump(key, rs, idx, m.predict(S))
        log(f"dumped {key}")


def dump_rs(sets, log):
    from owsim.policies import ReactiveSelect
    pol = ReactiveSelect(os.path.join(RESULTS, "extras", "reactive_select.json"))
    for rs, (table, arrs, idx, prefix) in sets.items():
        X = (np.asarray(arrs[f"{prefix}_state"][idx], float)[:, pol.cols] - pol.mu) / pol.sd
        p = {k: 1.0 / (1.0 + np.exp(-(X @ w + b))) for k, (w, b) in pol.coef.items()}
        np.savez_compressed(os.path.join(r2dir("dumps"), f"rs__{rs}.npz"), idx=idx, success=p["success"],
                            contact=p["contact"], damage=p["damage"], detach=p["detach"], tau=pol.tau,
                            theta=pol.theta)
    log("dumped rs")


def rs_scores(d, lam_b, lam_k):
    return d["success"] - lam_b * d["contact"] - lam_k * d["damage"] - 0.01 * float(d["tau"])


def fast(args):
    log = logger("rv2 prep fast")
    from revision2 import gbm
    if not os.path.exists(os.path.join(r2dir("gbm"), "models.pkl")):
        gbm.fit()
    sets = row_sets()
    dump_wm(WM_RUNS, sets, log)
    dump_gbm(sets, log)
    dump_rs(sets, log)
    table, _, idx, _ = sets["val"]
    tv = table.iloc[idx]
    th = {}
    pol_cal = read_json(os.path.join(RESULTS, "runs", "full_s0", "policy_cal.json"), {})
    _, pv = load_dump("full_s0_cal", "val")
    sel = select_theta(tv, scores_from_preds(*pv))
    th["wm_cal"] = dict(theta=float(pol_cal.get("theta", sel["theta"])), theta_recomputed=sel["theta"],
                        ess=sel["ess"], sweep=sweep_thresholds(tv, scores_from_preds(*pv)))
    log(f"wm_cal theta: paper {pol_cal.get('theta')} recomputed {sel['theta']}")
    for wk in ("wA", "wB"):
        lb, lk = WEIGHTS[wk]
        sel = select_theta(tv, scores_from_preds(*pv, lam_b=lb, lam_k=lk), reward=reward_cols(tv, lb, lk))
        th[f"wm_cal_{wk}"] = dict(theta=sel["theta"], ess=sel["ess"], lam_b=lb, lam_k=lk)
    _, pg = load_dump("gbm_cal", "val")
    for key, g in (("gbm2", GAMMA), ("gbm1", 0.0)):
        S = scores_from_preds(*pg, gamma=g)
        sel = select_theta(tv, S)
        th[key] = dict(theta=sel["theta"], ess=sel["ess"], gamma=g, sweep=sweep_thresholds(tv, S))
    d = np.load(os.path.join(r2dir("dumps"), "rs__val.npz"))
    for wk in ("wA", "wB"):
        lb, lk = WEIGHTS[wk]
        S = np.full((len(idx), 5), -np.inf)
        S[:, 0] = rs_scores(d, lb, lk)
        sel = select_theta(tv, S, reward=reward_cols(tv, lb, lk), grid=RS_GRID)
        th[f"rs_{wk}"] = dict(theta=sel["theta"], ess=sel["ess"], lam_b=lb, lam_k=lk)
    write_json(os.path.join(r2dir(), "thresholds.json"), th)
    log(f"thresholds: {th}")
    set_flag("prep_fast")


def nodyn(args):
    log = logger("rv2 prep nodyn")
    sets = row_sets()
    names = [f"nodyn_s{s}" for s in (0, 1, 2)]
    dump_wm(names, sets, log)
    table, _, idx, _ = sets["val"]
    tv = table.iloc[idx]
    th = read_json(os.path.join(r2dir(), "thresholds_nodyn.json"), {})
    for n in names:
        if not os.path.exists(dump_path(n + "_cal", "val")):
            continue
        _, p = load_dump(n + "_cal", "val")
        sel = select_theta(tv, scores_from_preds(*p, gamma=0.0))
        th[n] = dict(theta=sel["theta"], ess=sel["ess"], gamma=0.0)
    write_json(os.path.join(r2dir(), "thresholds_nodyn.json"), th)
    log(f"thresholds: {th}")
    set_flag("prep_nodyn")


def cf2(args):
    log = logger("rv2 prep cf2")
    from revision2.cf2 import SEQS, groups_from_table
    from owsim.dataset import load
    ddir = os.path.join(r2dir("cf2"), "dataset")
    table, arrs = load(ddir)
    keys, G = groups_from_table(table)
    rows0 = np.array([G[k][(0, 0)] for k in keys])
    sets = {"cf2_s0": (table, arrs, rows0, "pre")}
    for k_seq, seq in enumerate(SEQS):
        if len(seq) == 2:
            sets[f"cf2_s1q{k_seq}"] = (table, arrs, np.array([G[k].get((k_seq, 1), -1) for k in keys]), "pre")
    for k_, (t_, a_, idx, p_) in list(sets.items()):
        sets[k_] = (t_, a_, np.where(idx < 0, rows0, idx), p_)
    dump_wm([n for n in WM_RUNS if n.startswith(("full_", "no_action", "fullcf"))]
            + [f"nodyn_s{s}" for s in (0, 1, 2)], sets, log, calibrated_only=False)
    dump_gbm(sets, log)
    dump_rs(sets, log)
    set_flag("cf2_dump")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fast", "nodyn", "cf2"])
    args = ap.parse_args()
    {"fast": fast, "nodyn": nodyn, "cf2": cf2}[args.mode](args)


if __name__ == "__main__":
    main()
