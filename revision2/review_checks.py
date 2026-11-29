from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from owsim.common import RESULTS, write_json
import revision2.analysis as A
from revision2._common import splits, cf_groups


def _boot_seed(diff_fn, seeds, rng, n=2000):
    us = np.unique(seeds)
    rows = {u: np.nonzero(seeds == u)[0] for u in us}
    out = []
    for _ in range(n):
        ii = np.concatenate([rows[u] for u in rng.choice(us, len(us))])
        out.append(diff_fn(ii))
    out = np.array(out)
    p = 2 * min((out <= 0).mean(), (out >= 0).mean())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), max(float(p), 1.0 / n)


def offline_checks(res, L, rng):
    table, arrs, tr, va, te, va_all = splits()
    a_te = table["action"].values[te]
    c_te = table["contact"].values[te]
    res["test_contact_rates"] = dict(all=float(c_te.mean()), picks=float(c_te[a_te < 3].mean()),
                                     repositions=float(c_te[a_te >= 3].mean()))
    tr_c = table["contact"].values[tr]
    res["train_contact_rate"] = float(tr_c.mean())
    by_fol = {}
    for name, idx in (("train", tr), ("test", te)):
        t = table.iloc[idx]
        by_fol[name] = {str(k): float(v) for k, v in t.groupby("foliage").contact.mean().items()}
    res["contact_by_foliage"] = by_fol
    L += ["## Test contact rates", "",
          f"all executed actions {100 * c_te.mean():.1f}%, picks {100 * c_te[a_te < 3].mean():.1f}%, "
          f"repositions {100 * c_te[a_te >= 3].mean():.1f}%; training {100 * tr_c.mean():.1f}%", "",
          "contact by foliage (train / test): " + ", ".join(
              f"{k}: {100 * by_fol['train'][k]:.1f} / {100 * by_fol['test'][k]:.1f}" for k in sorted(by_fol["test"])), ""]

    def pick_auc(path, col=2):
        z = np.load(path)
        idx = z["idx"]
        a = table["action"].values[idx]
        m = a < 3
        return roc_auc_score(table["contact"].values[idx][m], z["P"][m, col])

    rows = {}
    for v in ["full", "rgb", "rgbd", "rgb_state", "no_action", "tdmpc", "vjepa"]:
        vals = [pick_auc(os.path.join(RESULTS, "offline", f"preds_{v}_s{s}.npz")) for s in range(3)]
        rows[v] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    rows["reactive"] = (float(pick_auc(os.path.join(RESULTS, "offline", "preds_reactive.npz"))), 0.0)
    for n in ("A1", "A5"):
        rows[n] = (float(pick_auc(os.path.join(RESULTS, "revision", "e0_baselines", f"preds_{n}.npz"))), 0.0)
    act = table["action"].values
    vals = []
    for s in range(3):
        idx, (P1, T1, P2, T2) = A._dump(f"nodyn_s{s}", "test")
        a = act[idx]
        m = a < 3
        p = P1[np.arange(len(idx)), np.clip(a, 0, 4), 2]
        vals.append(roc_auc_score(table["contact"].values[idx][m], p[m]))
    rows["outcome_terms_only"] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    res["contact_auroc_picks"] = rows
    L += ["## Contact AUROC on the 1,199 test pick attempts (Table 4)", "",
          "| model | mean | s.d. over training seeds |", "|---|---|---|"]
    L += [f"| {k} | {m:.3f} | {s:.3f} |" for k, (m, s) in rows.items()]
    L.append("")

    W = [np.load(os.path.join(RESULTS, "offline", f"preds_full_s{s}.npz")) for s in range(3)]
    Gb = np.load(os.path.join(RESULTS, "revision", "e0_baselines", "preds_A5.npz"))
    idx = W[0]["idx"]
    a = table["action"].values[idx]
    seed = table["seed"].values[idx]
    y = {"detach": table["detach"].values[idx], "contact": table["contact"].values[idx]}
    out = {}
    for name, col, lab, m in (("detachment (picks)", 0, "detach", a < 3), ("contact (picks)", 2, "contact", a < 3),
                              ("contact (all actions)", 2, "contact", a >= 0)):
        def diff(ii, col=col, lab=lab, m=m):
            ii = ii[m[ii]]
            yy = y[lab][ii]
            wm = np.mean([roc_auc_score(yy, w["P"][ii, col]) for w in W])
            return wm - roc_auc_score(yy, Gb["P"][ii, col])
        d0 = diff(np.arange(len(idx)))
        lo, hi, p = _boot_seed(diff, seed, rng)
        out[name] = dict(diff=float(d0), lo=lo, hi=hi, p=p)
    res["wm_minus_gbm_auroc"] = dict(n_test_seeds=int(len(np.unique(seed))), **out)
    L += [f"## World model (mean of 3 seeds) minus gradient-boosted trees, tree-seed cluster bootstrap "
          f"over {len(np.unique(seed))} test seeds", ""]
    L += [f"- {k}: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}], p={v['p']:.4f}" for k, v in out.items()]
    L.append("")


def concordance_checks(res, L, rng):
    import torch
    from owsim.counterfactual import _groups, _score_models
    from owsim.dataset import load
    from revision.e6_within_state import concordance, PICK_BRANCHES
    table, arrs = load(os.path.join(RESULTS, "cf", "dataset"))
    G = _groups(table)
    keys = sorted(G)
    seeds = np.array([table["seed"].values[G[k][0]] for k in keys])
    split = np.array([table["split"].values[G[k][0]] for k in keys])
    te = np.nonzero(split == "test")[0]
    Y = {c: np.array([[float(table[c].values[G[k][b]]) for b in PICK_BRANCHES] for k in keys])
         for c in ("success", "contact")}
    rows = np.array([G[k][0] for k in keys])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = _score_models(table, arrs, rows, dev, lambda *x: None)
    prior = {"success": np.tile([0.317, 0.167, 0.159], (len(keys), 1)),
             "contact": np.tile([0.635, 0.776, 0.786], (len(keys), 1))}
    out = {}
    for col, oi in (("success", 1), ("contact", 2)):
        cp = concordance(prior[col][te], Y[col][te])
        ok = np.isfinite(cp)
        per = []
        for s in range(3):
            name = f"full_s{s}"
            P = sc[name]["P"][te] if name in sc else sc[name + "_cal"]["P"][te]
            per.append(concordance(P[:, :3, oi], Y[col][te]))
        wm = np.nanmean(np.vstack(per), 0)
        d = (wm - cp)[ok]
        lo, hi, p = _boot_seed(lambda ii: d[ii].mean(), seeds[te][ok], rng)
        out[col] = dict(world_model=float(np.nanmean(wm[ok])), action_prior=float(cp[ok].mean()),
                        diff=float(d.mean()), lo=lo, hi=hi, p=p, n_groups=int(ok.sum()))
    res["within_state_concordance_vs_action_prior"] = out
    L += ["## Within-state concordance: world model versus a fixed action prior (Table 2 rates)", ""]
    L += [f"- {k}: world model {v['world_model']:.3f}, prior {v['action_prior']:.3f}, difference "
          f"{v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}], p={v['p']:.3f} ({v['n_groups']} groups)"
          for k, v in out.items()]
    L.append("")


def closed_loop_checks(res, L, rng):
    D, _ = A.table5_runs()
    e1 = lambda c: A._load(os.path.join(RESULTS, "revision", "e1_noise", "jobs", f"e1__clean__{c}__*.json"))
    WM = {"t5": D["World model, calibrated"], "nf": e1("wm_full_cal"), "rep": A.rv2_group("wmcal_rep")}
    ens = A._load(os.path.join(RESULTS, "revision", "e3_ensemble", "jobs", "e3__wm_ens3_cal__*.json"))
    seeds = sorted(set.intersection(*[set(v) for v in WM.values()]))
    out = {}
    L += ["## Three-model ensemble minus the per-seed mean of the three single-model runs", ""]
    for q, dd in (("harvest_success", 1), ("contact_rate", 1), ("throughput", 3), ("safe_return", 3)):
        pooled = {s: float(np.mean([WM[k][s]["metrics"][q] for k in WM])) for s in seeds}
        row = A.paired_vals({s: d["metrics"][q] for s, d in ens.items()}, pooled, rng)
        out[q] = row
        L.append(f"- {q}: {A.fmt_p(row, dd)}")
    res["ensemble_minus_three_run_mean"] = out
    L.append("")
    lat = {}
    for grp in ("wmcal_rep", "nolook", "gbm2_val", "gbm1_val", "nodyn", "rs_wA", "rs_wB"):
        c = np.zeros(6, int)
        for f in glob.glob(os.path.join(RESULTS, "revision2", "records", f"rv2__{grp}__9*.npz")):
            a = np.load(f, allow_pickle=True)["action"].astype(int)
            c += np.bincount(a, minlength=6)[:6]
        picks = int(c[:3].sum())
        lat[grp] = dict(counts=c.tolist(), picks=picks, lateral=int(c[1] + c[2]),
                        lateral_share_of_picks=float((c[1] + c[2]) / max(picks, 1)), decisions=int(c.sum()))
    res["actions_in_recorded_runs"] = lat
    L += ["## Actions in the closed-loop runs with per-decision records", "",
          "| run | center | left | right | repos-L | repos-R | skip | lateral share of picks |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {g} | " + " | ".join(str(x) for x in v["counts"]) + f" | {100 * v['lateral_share_of_picks']:.1f}% |"
          for g, v in lat.items()]
    L.append("")


def dataset_checks(res, L):
    t = pd.read_csv(os.path.join(RESULTS, "dataset", "table.csv"))
    c = t[t.action == 0]
    unflag = c[(c.success == 1) & (c.detach == 0)]
    res["center_harvested_without_detach_flag"] = dict(
        n=int(len(unflag)), harvested=int(c.success.sum()), detached=int(c.detach.sum()),
        detached_and_harvested=int(((c.detach == 1) & (c.success == 1)).sum()),
        with_collateral_drop=int((unflag.collateral_drops > 0).sum()), target_pull_zero=int((unflag.pull_max == 0).sum()))
    first = c[c.dec_idx == 0].copy()
    first["rank"] = first.groupby(["shard", "env"]).start_frame.rank(method="first")
    rates = {}
    for name, g in (("first decision on a fruit", first), ("later decisions", c[c.dec_idx > 0]),
                    ("first target of a tree", first[first["rank"] == 1]), ("later targets", first[first["rank"] > 1])):
        rates[name] = dict(n=int(len(g)), success=float(g.success.mean()), contact=float(g.contact.mean()))
    res["logged_center_pick_rates"] = rates
    tbl, _, keys, G = cf_groups(os.path.join(RESULTS, "dataset_cf"), n_branches=7)
    r = tbl["reward"].values
    act = tbl["action"].values
    best, cs, cc = [], [], []
    for k in keys:
        br = {b: (int(act[i]), r[i], i) for b, i in G[k].items()}
        centers = [(v, i) for b, (x, v, i) in sorted(br.items()) if x == 0]
        cs.append(tbl["success"].values[centers[0][1]])
        cc.append(tbl["contact"].values[centers[0][1]])
        vals = {0: centers[0][0]}
        vals.update({x: v for b, (x, v, i) in br.items() if x in (1, 2, 3, 4)})
        m = max(vals.values())
        best.append(5 if m <= 0 else min(x for x, v in vals.items() if v == m))
    best = np.array(best)
    acting = int((best != 5).sum())
    lateral = int(np.isin(best, [1, 2]).sum())
    res["counterfactual_groups"] = dict(groups=int(len(best)), oracle_acts=acting, lateral_best=lateral,
                                        lateral_share_of_acting=float(lateral / acting),
                                        restored_center_success=float(np.mean(cs)), restored_center_contact=float(np.mean(cc)))
    L += ["## Logged and restored center picks", ""]
    L += [f"- logged, {k}: n={v['n']}, success {100 * v['success']:.1f}%, contact {100 * v['contact']:.1f}%"
          for k, v in rates.items()]
    cg = res["counterfactual_groups"]
    L += [f"- restored (first center trial, {cg['groups']} groups): success {100 * cg['restored_center_success']:.1f}%, "
          f"contact {100 * cg['restored_center_contact']:.1f}%",
          f"- oracle-best lateral pick: {lateral} of {len(best)} groups; {100 * lateral / acting:.1f}% of the {acting} "
          f"groups in which the oracle acts",
          f"- harvested center picks without a detachment flag: {len(unflag)} (of {int(c.success.sum())} harvested; "
          f"{res['center_harvested_without_detach_flag']['with_collateral_drop']} with a collateral apple drop, "
          f"{res['center_harvested_without_detach_flag']['target_pull_zero']} with zero pull on the target)", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-concordance", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    L = ["# Additional checks reported in the revised manuscript", ""]
    offline_checks(res, L, rng)
    if not args.skip_concordance:
        concordance_checks(res, L, rng)
    closed_loop_checks(res, L, rng)
    dataset_checks(res, L)
    write_json(A.out_path("review_checks.json"), res)
    open(A.out_path("review_checks.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
