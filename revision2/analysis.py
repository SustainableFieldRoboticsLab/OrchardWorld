from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from owsim.common import RESULTS, read_json, write_json, logger

N_BOOT = 10000
FULL_MIN = 1.0
OUT = os.path.join(RESULTS, "revision2", "analysis")
TERMINATED_OK = ("ok", "all_done", "deadline")


def out_path(name):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def _load(pattern, seeds=None):
    out = {}
    for f in sorted(glob.glob(pattern)):
        d = read_json(f)
        if d and "metrics" in d and (seeds is None or d["job"]["seed"] in seeds):
            out[int(d["job"]["seed"])] = d
    return out


def table5_runs():
    from owsim.seeds16 import old_pattern, OLD_SEEDS
    rs_val = float(read_json(os.path.join(RESULTS, "extras", "reactive_select.json"))["theta"])
    keys = {"Detect-and-pick": "detect_and_pick", "Reactive retry": "reactive_retry",
            "Selective detector": f"rs__{rs_val:+.3f}", "World model, uncalibrated": "wm__+0.15",
            "World model, calibrated": "wm_cal"}
    D = {}
    for name, k in keys.items():
        a = _load(old_pattern(k), set(OLD_SEEDS))
        a.update(_load(os.path.join(RESULTS, "seeds16", "jobs", f"s16__{k}__*.json")))
        D[name] = a
    return D, keys


def seeds16_key(k):
    from owsim.seeds16 import old_pattern, OLD_SEEDS
    a = _load(old_pattern(k), set(OLD_SEEDS))
    a.update(_load(os.path.join(RESULTS, "seeds16", "jobs", f"s16__{k}__*.json")))
    return a


def rv2_group(group):
    return _load(os.path.join(RESULTS, "revision2", "jobs", f"rv2__{group}__*.json"))


def truncated(d):
    return d["summary"].get("status") not in TERMINATED_OK


def boot_ci(x, rng, n=N_BOOT):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan"))
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_vals(a, b, rng):
    from scipy import stats
    s = sorted(k for k in set(a) & set(b) if a[k] == a[k] and b[k] == b[k])
    d = np.array([a[k] - b[k] for k in s], float)
    if len(d) < 3:
        return None
    t, p = stats.ttest_1samp(d, 0.0)
    w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    m, lo, hi = boot_ci(d, rng)
    return dict(n=len(d), mean=m, lo=lo, hi=hi, t=float(t), p=float(p), p_wilcoxon=float(w),
                pos=int((d > 0).sum()))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def fmt_p(r, d=1):
    if r is None:
        return "n/a"
    return (f"{r['mean']:+.{d}f} [{r['lo']:+.{d}f}, {r['hi']:+.{d}f}], t={r['t']:+.2f}, p={r['p']:.3f}, "
            f"W p={r['p_wilcoxon']:.3f}, {r['pos']}/{r['n']}>0")


def fmt_ci(m, d=1):
    return f"{m[0]:.{d}f} [{m[1]:.{d}f}, {m[2]:.{d}f}]"


def metrics_from(d, treatment="S1", lam_b=0.25, lam_k=1.0):
    m, s = d["metrics"], d["summary"]
    envs = m["envs"]
    minutes = m["sim_minutes"]
    harvested, picks, ex = m["harvested"], m["pick_attempts"], m["executed"]
    con, dmg = m["contacts"], m["damages"]
    sum_tau = -(m["return_sum"] - harvested + 0.25 * con + dmg) / 0.01
    trunc = truncated(d)
    if treatment in ("S3", "S4"):
        minutes = FULL_MIN
    if treatment == "S4" and trunc:
        picks, ex, con, dmg = picks + envs, ex + envs, con + envs, dmg + envs
        sum_tau += envs * 2.3
    ret = harvested - lam_b * con - lam_k * dmg - 0.01 * sum_tau
    return dict(harvest_success=100.0 * harvested / picks if picks else float("nan"),
                contact_rate=100.0 * con / ex if ex else float("nan"),
                damage_rate=100.0 * dmg / ex if ex else float("nan"),
                throughput=harvested / (envs * minutes), safe_return=ret / (envs * minutes),
                skip_rate=m["skip_rate"], repos_rate=m.get("repos_rate", float("nan")))


def failures(args):
    log = logger("analysis failures")
    rng = np.random.default_rng(0)
    L = ["# Simulator failures (non-finite physics) by controller and condition", "",
         "Truncated = episode stopped by the finite-state check (every 120 frames = 2 s). Stop time = simulated "
         "seconds until the stop. Decisions = completed decisions logged before the stop (the decision in "
         "progress at the stop is not logged). Denominators of all per-minute metrics = 16 robots x simulated "
         "time until the end or the stop.", ""]
    res = {}

    def block(title, groups):
        L.extend([f"## {title}", "", "| controller / condition | episodes | truncated | seeds truncated | "
                  "stop time s (median, range) | decisions before stop (median) |", "|---|---|---|---|---|---|"])
        for name, runs in groups.items():
            tr = {s: d for s, d in runs.items() if truncated(d)}
            st = [d["summary"]["sim_s"] for d in tr.values()]
            dec = [d["metrics"]["decisions"] for d in tr.values()]
            L.append(f"| {name} | {len(runs)} | {len(tr)} ({100 * len(tr) / max(len(runs), 1):.1f}%) | "
                     f"{', '.join(str(s) for s in sorted(tr)) or '-'} | "
                     + (f"{np.median(st):.0f} ({min(st):.0f}-{max(st):.0f})" if st else "-") + " | "
                     + (f"{np.median(dec):.0f}" if dec else "-") + " |")
            res[f"{title} / {name}"] = dict(n=len(runs), truncated=sorted(tr), stop_s=st)
        L.append("")

    D, _ = table5_runs()
    block("Table 5 (16 unseen seeds, nominal)", D)
    C = os.path.join(RESULTS, "control", "jobs")
    ctr = ["detect_and_pick", "reactive_retry", "wm_full", "wm_rgbd", "wm_rgb_state", "wm_no_action",
           "wm_full_noskip", "wm_tdmpc", "wm_vjepa"]
    block("Table 7 (8 main seeds, nominal)", {c: _load(os.path.join(C, f"main__nominal__{c}__*.json")) for c in ctr})
    E5 = os.path.join(RESULTS, "revision", "e5_robustness", "jobs")
    conds = ["nominal", "foliage_low", "foliage_high", "fruit_sparse", "fruit_dense", "light_altered", "trees_seen"]
    G = {}
    for cond in conds:
        for c in ["detect_and_pick", "reactive_retry", "wm_full", "wm_vjepa"]:
            r = _load(os.path.join(C, f"shift__{cond}__{c}__*.json"))
            r.update(_load(os.path.join(E5, f"shift__{cond}__{c}__*.json")))
            G[f"{cond} / {c}"] = r
    block("Table 8 (robustness shifts, 8 seeds per cell)", G)
    allshift = [d for f in glob.glob(os.path.join(C, "shift__*.json")) + glob.glob(os.path.join(E5, "shift__*.json"))
                for d in [read_json(f)] if d and "metrics" in d]
    n_tr = sum(truncated(d) for d in allshift)
    L.append(f"All stress-test episodes (Table 8): {len(allshift)}, truncated {n_tr} "
             f"({100 * n_tr / max(len(allshift), 1):.1f}%).")
    by_seed = {}
    for d in allshift:
        by_seed.setdefault(d["job"]["seed"], []).append(truncated(d))
    L.append(f"Truncation by tree seed (stress tests): " + ", ".join(
        f"{s}: {sum(v)}/{len(v)}" for s, v in sorted(by_seed.items()) if sum(v)) + ".")
    by_ctrl = {}
    for d in allshift:
        by_ctrl.setdefault(d["job"]["controller"], []).append(truncated(d))
    L.append("Truncation by controller (stress tests): " + ", ".join(
        f"{c}: {sum(v)}/{len(v)}" for c, v in sorted(by_ctrl.items())) + ".")
    L.append("")
    E1 = {}
    for f in glob.glob(os.path.join(RESULTS, "revision", "e1_noise", "jobs", "*.json")):
        d = read_json(f)
        if d and "metrics" in d:
            k = "__".join(os.path.basename(f).split("__")[1:3])
            E1.setdefault(k, {})[d["job"]["seed"]] = d
    block("Table 9 (localization noise, 16 seeds per cell)", dict(sorted(E1.items())))

    L += ["## Collection batches", ""]
    shards = [read_json(f) for f in sorted(glob.glob(os.path.join(RESULTS, "collect", "shards", "b*.json")))]
    shards = [s for s in shards if s]
    nanb = [s for s in shards if s["status"] == "nan"]
    L.append(f"{len(shards)} batches; {len(nanb)} stopped by non-finite physics "
             f"(incl. those with zero decisions). Stop time (s): median "
             f"{np.median([s['sim_s'] for s in nanb]):.0f}, range {min(s['sim_s'] for s in nanb):.0f}-"
             f"{max(s['sim_s'] for s in nanb):.0f}.")
    for key in ("foliage", "apples"):
        vals = sorted({s["spec"][key] for s in shards})
        L.append(f"- by {key}: " + ", ".join(
            f"{v}: {sum(1 for s in nanb if s['spec'][key] == v)}/{sum(1 for s in shards if s['spec'][key] == v)}"
            for v in vals))
    import pandas as pd
    t = pd.read_csv(os.path.join(RESULTS, "dataset", "table.csv"))
    bad = t["batch_status"].fillna("nan") == "nan"
    pick = t["action"].isin([0, 1, 2])
    ex = t["skipped"] == 0
    for lab, m in (("stopped batches", bad), ("other batches", ~bad)):
        L.append(f"- {lab}: {int(m.sum())} decisions; harvest/pick {100 * t.success[m & pick].mean():.1f}%, "
                 f"contact {100 * t.contact[m & ex].mean():.1f}%, damage {100 * t.damage[m & ex].mean():.1f}%, "
                 f"branches broken per executed action {t.branches_broken[m & ex].mean():.3f}")
    L.append("")
    tb = t[bad & ex].copy()
    if len(tb):
        last = tb.groupby(["shard", "env"])["end_frame"].transform("max") == tb["end_frame"]
        L.append(f"- within stopped batches, the last logged decision of each tree vs earlier decisions: "
                 f"damage {100 * tb.damage[last].mean():.1f}% vs {100 * tb.damage[~last].mean():.1f}%, "
                 f"contact {100 * tb.contact[last].mean():.1f}% vs {100 * tb.contact[~last].mean():.1f}% "
                 f"(n = {int(last.sum())} / {int((~last).sum())})")
    L.append("")

    idle = [read_json(f) for f in sorted(glob.glob(os.path.join(RESULTS, "revision2", "jobs", "rv2__idle*.json")))
            + sorted(glob.glob(os.path.join(RESULTS, "revision2", "jobs", "rv2__skip*.json")))]
    idle = [d for d in idle if d and "summary" in d]
    if idle:
        L += ["## Trees re-simulated without robot actions (idle) or with always-skip", "",
              "| job | status | simulated s | stop in the original runs |", "|---|---|---|---|"]
        orig = {}
        for name, runs in D.items():
            for s, d in runs.items():
                if truncated(d):
                    orig.setdefault(s, []).append(round(d["summary"]["sim_s"]))
        for d in idle:
            s = d["job"]["seed"]
            o = orig.get(s) or ([round(read_json(os.path.join(RESULTS, "collect", "shards", f"b{s}.json"))["sim_s"])]
                                if d["job"].get("collect") else [])
            L.append(f"| {d['job']['id']} | {d['summary']['status']} | {d['summary']['sim_s']:.0f} | {o or '-'} |")
        L.append("")

    L += ["## Sensitivity of the Table 5 comparisons to the treatment of truncated episodes", "",
          "S1 as reported; S2 complete case (seeds where either compared controller was truncated are dropped); "
          "S3 full-horizon denominators (lost time counts as time without harvest); S4 = S3 + each robot of a "
          "truncated episode charged one failed pick with contact and damage.", ""]
    ref = "World model, calibrated"
    sens = {}
    for other in [k for k in D if k != ref]:
        for tr in ("S1", "S2", "S3", "S4"):
            A, B = D[ref], D[other]
            if tr == "S2":
                keep = [s for s in set(A) & set(B) if not truncated(A[s]) and not truncated(B[s])]
                A = {s: A[s] for s in keep}
                B = {s: B[s] for s in keep}
            mt = "S1" if tr == "S2" else tr
            MA = {s: metrics_from(d, mt) for s, d in A.items()}
            MB = {s: metrics_from(d, mt) for s, d in B.items()}
            row = {}
            for q, dd in (("harvest_success", 1), ("contact_rate", 1), ("damage_rate", 1), ("safe_return", 3),
                          ("throughput", 3)):
                row[q] = paired_vals({s: v[q] for s, v in MA.items()}, {s: v[q] for s, v in MB.items()}, rng)
            sens[f"{other}/{tr}"] = row
            L.append(f"- WM-cal − {other}, {tr} (n={row['harvest_success']['n'] if row['harvest_success'] else 0}): "
                     f"success {fmt_p(row['harvest_success'])}; contact {fmt_p(row['contact_rate'])}; "
                     f"damage {fmt_p(row['damage_rate'])}; safe return {fmt_p(row['safe_return'], 3)}; "
                     f"throughput {fmt_p(row['throughput'], 3)}")
        L.append("")
    L += ["### Means under each treatment", "", "| controller | treatment | success | contact | damage | fpm | return |",
          "|---|---|---|---|---|---|---|"]
    means = {}
    for name, runs in D.items():
        for tr in ("S1", "S3", "S4"):
            M = [metrics_from(d, tr) for d in runs.values()]
            a = {q: boot_ci([m[q] for m in M], rng) for q in ("harvest_success", "contact_rate", "damage_rate",
                                                               "throughput", "safe_return")}
            means[f"{name}/{tr}"] = a
            L.append(f"| {name} | {tr} | {fmt_ci(a['harvest_success'])} | {fmt_ci(a['contact_rate'])} | "
                     f"{fmt_ci(a['damage_rate'])} | {fmt_ci(a['throughput'], 3)} | {fmt_ci(a['safe_return'], 3)} |")
    open(out_path("failures.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("failures.json"), dict(blocks=res, sensitivity=sens, means=means))
    log(f"wrote {out_path('failures.md')}")


def table5(args):
    log = logger("analysis table5")
    rng = np.random.default_rng(1)
    D, _ = table5_runs()
    ref = "World model, calibrated"
    L = ["# Table 5 with damage, and sensitivity of the ranking to the penalty weights", ""]
    L += ["| controller | n | success | contact | damage | skip | repos | fpm | return |", "|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for name, runs in D.items():
        M = [d["metrics"] for d in runs.values()]
        a = {q: boot_ci([m[q] for m in M], rng) for q in ("harvest_success", "contact_rate", "damage_rate",
                                                           "skip_rate", "repos_rate", "throughput", "safe_return")}
        agg[name] = a
        L.append(f"| {name} | {len(M)} | {fmt_ci(a['harvest_success'])} | {fmt_ci(a['contact_rate'])} | "
                 f"{fmt_ci(a['damage_rate'])} | {fmt_ci(a['skip_rate'])} | {fmt_ci(a['repos_rate'], 2)} | "
                 f"{fmt_ci(a['throughput'], 3)} | {fmt_ci(a['safe_return'], 3)} |")
    L += ["", "## Paired damage differences (WM-cal minus other), Holm over the four comparisons", ""]
    others = [k for k in D if k != ref]
    rr = [paired_vals({s: d["metrics"]["damage_rate"] for s, d in D[ref].items()},
                      {s: d["metrics"]["damage_rate"] for s, d in D[o].items()}, rng) for o in others]
    adj = holm([r["p"] for r in rr])
    pd_ = {}
    for o, r, a in zip(others, rr, adj):
        L.append(f"- vs {o}: {fmt_p(r)}, p_holm={a:.3f}")
        pd_[o] = dict(r, p_holm=float(a))
    L += ["", "## Ranking under other penalty weights (decisions fixed; evaluation reward re-weighted)", "",
          "lambda_b = contact weight, lambda_k = damage weight. P(first) = share of 10,000 seed-bootstrap "
          "resamples in which the calibrated world model has the highest mean safe return.", "",
          "| lambda_b | lambda_k | " + " | ".join(D) + " | WM-cal rank | P(WM-cal first) |",
          "|---|---|" + "---|" * len(D) + "---|---|"]
    rw = {}
    seeds = sorted(set.intersection(*[set(v) for v in D.values()]))
    for lb in (0.0, 0.1, 0.25, 0.5, 1.0):
        for lk in (0.0, 0.5, 1.0, 2.0):
            V = np.array([[metrics_from(D[n][s], "S1", lb, lk)["safe_return"] for s in seeds] for n in D])
            mean = V.mean(1)
            names = list(D)
            rank = 1 + int((mean > mean[names.index(ref)]).sum())
            idx = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds)))
            bm = V[:, idx].mean(2)
            pfirst = float((bm.argmax(0) == names.index(ref)).mean())
            rw[f"{lb}/{lk}"] = dict(mean=mean.tolist(), rank=rank, p_first=pfirst)
            L.append(f"| {lb} | {lk} | " + " | ".join(f"{x:+.3f}" for x in mean) + f" | {rank} | {pfirst:.3f} |")
    open(out_path("table5.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("table5.json"), dict(agg=agg, damage_paired=pd_, reweight=rw, seeds=seeds))
    log(f"wrote {out_path('table5.md')}")


def _curve_existing():
    from owsim.theta_sweep import THETAS
    rs = read_json(os.path.join(RESULTS, "extras", "reactive_select.json"))
    C = {"World model (uncalibrated)": {f"wm {th:+.2f}": seeds16_key(f"wm__{th:+.2f}") for th in THETAS},
         "Selective detector": {f"rs {th:+.3f}": seeds16_key(f"rs__{th:+.3f}") for th in rs["sweep_thetas"]}}
    C["World model (uncalibrated)"]["wm noskip"] = seeds16_key("wm__noskip")
    cal = {"wm_cal val": seeds16_key("wm_cal")}
    for q in range(4):
        g = rv2_group(f"wmcal_q{q}")
        if g:
            cal[f"wm_cal q{q}"] = g
    if len(cal) > 1:
        C["World model (calibrated)"] = cal
    gb = {}
    if rv2_group("gbm2_val"):
        gb["gbm2 val"] = rv2_group("gbm2_val")
    for q in range(4):
        g = rv2_group(f"gbm2_q{q}")
        if g:
            gb[f"gbm2 q{q}"] = g
    if len(gb) > 1:
        C["Gradient-boosted trees"] = gb
    return C


def _interp(points, T):
    P = sorted((x, y) for x, y in points if x == x and y == y)
    if len(P) < 2 or T < P[0][0] or T > P[-1][0]:
        return float("nan")
    xs, ys = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    ux = np.unique(xs)
    uy = np.array([ys[xs == u].mean() for u in ux])
    return float(np.interp(T, ux, uy))


def matched(args):
    log = logger("analysis matched")
    rng = np.random.default_rng(2)
    C = _curve_existing()
    Q = [("harvest_success", 1), ("contact_rate", 1), ("damage_rate", 1), ("safe_return", 3)]
    L = ["# Comparisons at common throughput", ""]
    mean_tp = {c: {k: float(np.nanmean([d["metrics"]["throughput"] for d in v.values()])) for k, v in pts.items()}
               for c, pts in C.items()}
    for c, v in mean_tp.items():
        L.append(f"- {c}: mean throughput of the points " + ", ".join(f"{k} {x:.3f}" for k, x in sorted(v.items(), key=lambda z: z[1])))
    L.append("")
    wm, rs = C["World model (uncalibrated)"], C["Selective detector"]
    L += ["## (a) Nearest-point rule of Table 6, with tolerance |dT| <= 0.05 fruit/robot/min", ""]
    pairs = []
    for rk in rs:
        wk = min(wm, key=lambda w: abs(mean_tp["World model (uncalibrated)"][w] - mean_tp["Selective detector"][rk]))
        dT = mean_tp["World model (uncalibrated)"][wk] - mean_tp["Selective detector"][rk]
        pairs.append((rk, wk, dT))
    kept = [p for p in pairs if abs(p[2]) <= 0.05]
    tolres = {}
    for q, dd in Q:
        res = [paired_vals({s: d["metrics"][q] for s, d in wm[wk].items()},
                           {s: d["metrics"][q] for s, d in rs[rk].items()}, rng) for rk, wk, _ in kept]
        adj = holm([r["p"] for r in res])
        for (rk, wk, dT), r, a in zip(kept, res, adj):
            tolres[f"{q}/{wk}/{rk}"] = dict(r, p_holm=float(a), dT=dT)
            L.append(f"- {q}: {wk} vs {rk} (dT {dT:+.3f}): {fmt_p(r, dd)}, p_holm={a:.3f}")
    L.append("dropped pairs: " + ", ".join(f"{wk} vs {rk} (dT {dT:+.3f})" for rk, wk, dT in pairs if abs(dT) > 0.05))
    L.append("")
    L += ["## (b) Per-seed linear interpolation along each threshold curve, common throughput grid", "",
          "For every seed, each metric is interpolated linearly in throughput between that seed's threshold points "
          "of a controller (no extrapolation). Differences are paired over the seeds where both curves cover the "
          "grid value; 95% seed-bootstrap CI; Holm over grid values per metric.", ""]
    grid = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    comps = [("World model (uncalibrated)", "Selective detector")]
    if "World model (calibrated)" in C:
        comps += [("World model (calibrated)", "Selective detector"), ("World model (calibrated)", "World model (uncalibrated)")]
    if "Gradient-boosted trees" in C:
        comps += [("World model (calibrated)", "Gradient-boosted trees"), ("Gradient-boosted trees", "Selective detector")]
    interp = {}

    def seed_curve(pts, q):
        out = {}
        for d_by_seed in pts.values():
            for s, d in d_by_seed.items():
                out.setdefault(s, []).append((d["metrics"]["throughput"], d["metrics"][q]))
        return out

    for a, b in comps:
        L.append(f"### {a} minus {b}")
        L.append("")
        L.append("| throughput | " + " | ".join(q for q, _ in Q) + " |")
        L.append("|---|" + "---|" * len(Q))
        rows = {}
        for q, dd in Q:
            A, B = seed_curve(C[a], q), seed_curve(C[b], q)
            res = []
            for T in grid:
                ia = {s: _interp(p, T) for s, p in A.items()}
                ib = {s: _interp(p, T) for s, p in B.items()}
                res.append(paired_vals(ia, ib, rng))
            ok = [i for i, r in enumerate(res) if r is not None and r["n"] >= 8]
            adj = holm([res[i]["p"] for i in ok]) if ok else []
            for i, a_ in zip(ok, adj):
                res[i]["p_holm"] = float(a_)
            rows[q] = res
        for i, T in enumerate(grid):
            cells = []
            for q, dd in Q:
                r = rows[q][i]
                if r is None or r["n"] < 8:
                    cells.append("n/a" if r is None else f"(n={r['n']})")
                else:
                    cells.append(f"{r['mean']:+.{dd}f} [{r['lo']:+.{dd}f}, {r['hi']:+.{dd}f}] p_h={r['p_holm']:.3f} W={r['p_wilcoxon']:.3f} n={r['n']}")
            L.append(f"| {T:.2f} | " + " | ".join(cells) + " |")
        interp[f"{a} - {b}"] = {q: [None if r is None else r for r in v] for q, v in rows.items()}
        L.append("")

    L += ["## (c) Mean curves interpolated at common throughput; paired seed bootstrap (primary)", "",
          "Each controller's threshold points are averaged over the 16 seeds; the mean metric is interpolated "
          "linearly in mean throughput (no extrapolation). Seeds are resampled jointly for both controllers "
          "(2,000 paired bootstrap resamples); p = two-sided bootstrap p value; Holm over grid values per metric.", ""]
    seeds_all = sorted({s for pts in C.values() for v in pts.values() for s in v})
    grid_c = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]

    def arr(pts, q):
        keys = list(pts)
        X = np.array([[pts[k][s]["metrics"]["throughput"] if s in pts[k] else np.nan for s in seeds_all] for k in keys])
        Y = np.array([[pts[k][s]["metrics"][q] if s in pts[k] else np.nan for s in seeds_all] for k in keys])
        return X, Y

    def curve_at(X, Y, idx, T):
        mx = np.nanmean(X[:, idx], 1)
        my = np.nanmean(Y[:, idx], 1)
        o = np.argsort(mx)
        mx, my = mx[o], my[o]
        if T < mx[0] or T > mx[-1]:
            return np.nan
        return float(np.interp(T, mx, my))

    boot_idx = rng.integers(0, len(seeds_all), size=(2000, len(seeds_all)))
    bootres = {}
    for a, b in comps:
        L.append(f"### {a} minus {b}")
        L.append("")
        L.append("| throughput | " + " | ".join(q for q, _ in Q) + " |")
        L.append("|---|" + "---|" * len(Q))
        R = {}
        for q, dd in Q:
            Xa, Ya = arr(C[a], q)
            Xb, Yb = arr(C[b], q)
            full = np.arange(len(seeds_all))
            res = []
            for T in grid_c:
                d0 = curve_at(Xa, Ya, full, T) - curve_at(Xb, Yb, full, T)
                if d0 != d0:
                    res.append(None)
                    continue
                bs = np.array([curve_at(Xa, Ya, ix, T) - curve_at(Xb, Yb, ix, T) for ix in boot_idx])
                bs = bs[bs == bs]
                p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if len(bs) else float("nan")
                res.append(dict(mean=float(d0), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                p=p, n_boot=int(len(bs))))
            ok = [i for i, r in enumerate(res) if r is not None]
            for i, a_ in zip(ok, holm([max(res[i]["p"], 1.0 / 2000) for i in ok]) if ok else []):
                res[i]["p_holm"] = float(a_)
            R[q] = res
        for i, T in enumerate(grid_c):
            cells = []
            for q, dd in Q:
                r = R[q][i]
                cells.append("outside" if r is None else
                             f"{r['mean']:+.{dd}f} [{r['lo']:+.{dd}f}, {r['hi']:+.{dd}f}] p={r['p']:.3f} p_h={r['p_holm']:.3f}")
            L.append(f"| {T:.2f} | " + " | ".join(cells) + " |")
        bootres[f"{a} - {b}"] = R
        L.append("")
    open(out_path("matched.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("matched.json"), dict(grid=grid, tolerance=tolres, interp=interp, mean_tp=mean_tp,
                                              grid_c=grid_c, boot=bootres))
    log(f"wrote {out_path('matched.md')}")


def _records(jid):
    f = os.path.join(RESULTS, "revision2", "records", jid + ".npz")
    return np.load(f) if os.path.exists(f) else None


def closed(args):
    log = logger("analysis closed")
    rng = np.random.default_rng(3)
    D, _ = table5_runs()
    ref = "World model, calibrated"
    new = {"WM-cal, re-run": "wmcal_rep", "WM-cal, no look-ahead (gamma=0)": "nolook", "WM without future-state objectives": "nodyn",
           "GBM, two-step look-ahead": "gbm2_val", "GBM, no look-ahead": "gbm1_val"}
    R = {k: D[k] for k in ("Detect-and-pick", "Reactive retry", "Selective detector", ref)}
    for k, g in new.items():
        r = rv2_group(g)
        if r:
            R[k] = r
    qs = [("harvest_success", 1), ("contact_rate", 1), ("damage_rate", 1), ("skip_rate", 1), ("repos_rate", 2),
          ("throughput", 3), ("safe_return", 3)]
    L = ["# Closed loop, 16 unseen seeds (nominal): new controllers", "",
         "| controller | n | trunc. | " + " | ".join(q for q, _ in qs) + " | latency ms (median) |",
         "|---|---|---|" + "---|" * len(qs) + "---|"]
    agg = {}
    for name, runs in R.items():
        a = {q: boot_ci([d["metrics"][q] for d in runs.values()], rng) for q, _ in qs}
        lat = [d["summary"].get("policy_latency_ms") for d in runs.values() if d["summary"].get("policy_latency_ms")]
        a["latency_ms"] = float(np.median(lat)) if lat else float("nan")
        a["n"], a["trunc"] = len(runs), sum(truncated(d) for d in runs.values())
        agg[name] = a
        L.append(f"| {name} | {a['n']} | {a['trunc']} | " + " | ".join(fmt_ci(a[q], dd) for q, dd in qs)
                 + f" | {a['latency_ms']:.1f} |")
    L += ["", "## Paired differences (16 seeds; S1 and complete-case S2)", ""]
    pairs = [(ref, k) for k in R if k != ref] + [("GBM, two-step look-ahead", "GBM, no look-ahead"),
                                                ("GBM, two-step look-ahead", "Selective detector"),
                                                ("WM without future-state objectives", "GBM, no look-ahead"),
                                                ("WM-cal, no look-ahead (gamma=0)", "WM without future-state objectives"),
                                                ("WM-cal, no look-ahead (gamma=0)", "GBM, no look-ahead")]
    P = {}
    for a, b in pairs:
        if a not in R or b not in R:
            continue
        for tr in ("S1", "S2"):
            A, B = R[a], R[b]
            if tr == "S2":
                keep = [s for s in set(A) & set(B) if not truncated(A[s]) and not truncated(B[s])]
                A, B = {s: A[s] for s in keep}, {s: B[s] for s in keep}
            row = {q: paired_vals({s: d["metrics"][q] for s, d in A.items()},
                                  {s: d["metrics"][q] for s, d in B.items()}, rng) for q, _ in qs if q != "repos_rate"}
            P[f"{a} - {b} / {tr}"] = row
            L.append(f"- **{a} − {b}** ({tr}): " + "; ".join(f"{q} {fmt_p(row[q], dd)}" for q, dd in qs if q != "repos_rate"))
        L.append("")
    from revision2._common import WEIGHTS
    W = {}
    for wk in ("wA", "wB"):
        lb, lk = WEIGHTS[wk]
        G = {f"WM-cal planned with weights {wk}": rv2_group(f"wm_{wk}"), f"Selective planned with weights {wk}": rv2_group(f"rs_{wk}"),
             "WM-cal (default planner)": D[ref], "Selective (default)": D["Selective detector"],
             "Detect-and-pick": D["Detect-and-pick"], "Reactive retry": D["Reactive retry"]}
        G = {k: v for k, v in G.items() if v}
        if len(G) < 5:
            continue
        L += [f"## Penalty weights {wk}: lambda_b={lb}, lambda_k={lk} (evaluation reward uses the same weights)", "",
              "| controller | success | contact | damage | fpm | return (re-weighted) |", "|---|---|---|---|---|---|"]
        M = {k: {s: metrics_from(d, "S1", lb, lk) for s, d in v.items()} for k, v in G.items()}
        for k, v in M.items():
            a = {q: boot_ci([m[q] for m in v.values()], rng) for q in ("harvest_success", "contact_rate", "damage_rate", "throughput", "safe_return")}
            L.append(f"| {k} | {fmt_ci(a['harvest_success'])} | {fmt_ci(a['contact_rate'])} | {fmt_ci(a['damage_rate'])} | "
                     f"{fmt_ci(a['throughput'], 3)} | {fmt_ci(a['safe_return'], 3)} |")
            W[f"{wk}/{k}"] = a
        top = f"WM-cal planned with weights {wk}"
        for o in M:
            if o != top and top in M:
                r = paired_vals({s: m["safe_return"] for s, m in M[top].items()}, {s: m["safe_return"] for s, m in M[o].items()}, rng)
                W[f"{wk}/{top} - {o}"] = r
                L.append(f"- return: {top} − {o}: {fmt_p(r, 3)}")
        L.append("")
    L += ["## Contact definition: closed-loop contact rate under alternative thresholds (new runs with records)", "",
          "Rows: displacement threshold (cm) x minimum contact frames; the paper's definition is 5 cm x 2 frames.", ""]
    cd = {}
    groups = {k: g for k, g in new.items()}
    groups.update({f"WM-cal {wk}": f"wm_{wk}" for wk in ("wA", "wB")})
    for name, g in groups.items():
        recs = [_records(f"rv2__{g}__{s}") for s in range(900000, 900016)]
        recs = [r for r in recs if r is not None and len(r["action"])]
        if not recs:
            continue
        row = {}
        for disp in (0.025, 0.05, 0.10):
            for fr in (1, 2, 5):
                per = []
                for r in recs:
                    ex = r["action"] != 5
                    c = ((r["arm_wood_frames"] + r["base_wood_frames"]) >= fr) & (r["wood_disp"] >= disp)
                    per.append(100.0 * c[ex].mean() if ex.any() else np.nan)
                row[f"{disp * 100:g}cm/{fr}f"] = float(np.nanmean(per))
        cd[name] = row
    if cd:
        cols = list(next(iter(cd.values())))
        L.append("| controller | " + " | ".join(cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for k, v in cd.items():
            L.append(f"| {k} | " + " | ".join(f"{v[c]:.1f}" for c in cols) + " |")
    open(out_path("closed.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("closed.json"), dict(agg=agg, paired=P, weights=W, contact_defs=cd))
    log(f"wrote {out_path('closed.md')}")


def _dump(model, rowset):
    f = os.path.join(RESULTS, "revision2", "dumps", f"{model}__{rowset}.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    return d["idx"], (d["P1"], d["T1"], d["P2"], d["T2"])


def _val_table():
    from revision2._common import splits
    table, arrs, tr, va, te, va_all = splits()
    return table


def _cluster_diff(a, b, clusters, rng, n=N_BOOT):
    d = np.asarray(a, float) - np.asarray(b, float)
    u = np.unique(clusters)
    idx = [np.nonzero(clusters == c)[0] for c in u]
    sums = np.array([d[i].sum() for i in idx])
    cnts = np.array([len(i) for i in idx])
    pick = rng.integers(0, len(u), size=(n, len(u)))
    bs = sums[pick].sum(1) / cnts[pick].sum(1)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=max(p, 1.0 / n))


def _policies_on(rowset, lam_b=0.25, lam_k=1.0, picks_only=False, include=None):
    from revision2._common import select_theta, reward_cols, GRID
    from revision2.models import scores_from_preds
    from revision2.prep import RS_GRID
    tv = _VAL["table"]
    rv = reward_cols(tv, lam_b, lam_k)
    out = {}

    def choose(S, th):
        S = S.copy()
        if picks_only:
            S[:, 3:] = -np.inf
        best = S.argmax(1)
        return np.where(S.max(1) < th, -1, best)

    def add(name, model, gamma, grid=GRID):
        v, x = _dump(model, "val"), _dump(model, rowset)
        if v is None or x is None:
            return
        Sv = scores_from_preds(*v[1], lam_b=lam_b, lam_k=lam_k, gamma=gamma)
        if picks_only:
            Sv[:, 3:] = -np.inf
        th = select_theta(_VAL["tv_of"](v[0]), Sv,
                          reward=rv[_VAL["pos_of"](v[0])], grid=grid)["theta"]
        out.setdefault(name, []).append(choose(scores_from_preds(*x[1], lam_b=lam_b, lam_k=lam_k, gamma=gamma), th))

    for s in (0, 1, 2):
        add("World model (uncalibrated)", f"full_s{s}", 0.95)
        add("World model (calibrated)", f"full_s{s}_cal", 0.95)
        add("World model, no look-ahead (calibrated)", f"full_s{s}_cal", 0.0)
        add("World model + counterfactual data (calibrated)", f"fullcf_s{s}_cal", 0.95)
        add("No action input (calibrated)", f"no_action_s{s}_cal", 0.95)
        add("WM without future-state objectives (calibrated)", f"nodyn_s{s}_cal", 0.0)
    add("GBM, two-step look-ahead (calibrated)", "gbm_cal", 0.95)
    add("GBM, no look-ahead (calibrated)", "gbm_cal", 0.0)
    rsv = np.load(os.path.join(RESULTS, "revision2", "dumps", "rs__val.npz"))
    rsx = os.path.join(RESULTS, "revision2", "dumps", f"rs__{rowset}.npz")
    if os.path.exists(rsx):
        rsx = np.load(rsx)
        sc = lambda d: d["success"] - lam_b * d["contact"] - lam_k * d["damage"] - 0.01 * float(d["tau"])
        Sv = np.full((len(rsv["idx"]), 5), -np.inf)
        Sv[:, 0] = sc(rsv)
        th = select_theta(_VAL["tv_of"](rsv["idx"]), Sv, reward=rv[_VAL["pos_of"](rsv["idx"])], grid=RS_GRID)["theta"]
        out["Selective detector"] = [np.where(sc(rsx) >= th, 0, -1)]
    if include:
        out = {k: v for k, v in out.items() if k in include}
    return out


_VAL = {}


def _init_val():
    if _VAL:
        return
    table = _val_table()
    d = _dump("full_s0", "val")
    idx = d[0]
    pos = {int(i): k for k, i in enumerate(idx)}
    _VAL["table"] = table.iloc[idx].reset_index(drop=True)
    _VAL["idx"] = idx
    _VAL["pos_of"] = lambda ix: np.array([pos[int(i)] for i in ix])
    _VAL["tv_of"] = lambda ix: _VAL["table"].iloc[_VAL["pos_of"](ix)]


def cf(args):
    from owsim.counterfactual import BRANCHES, CENTER1
    from revision2._common import cf_groups
    log = logger("analysis cf")
    rng = np.random.default_rng(4)
    _init_val()
    table, arrs, keys, G = cf_groups(os.path.join(RESULTS, "cf", "dataset"), n_branches=len(BRANCHES))
    seeds = np.array([table["seed"].values[G[k][0]] for k in keys])
    split = np.array([table["split"].values[G[k][0]] for k in keys])
    br = [CENTER1, 2, 3, 4, 5]
    col = lambda c: np.array([[float(table[c].values[G[k][b]]) for b in br] for k in keys])
    Y = {c: col(c) for c in ("success", "contact", "damage", "tau", "wood_disp", "arm_wood_frames", "base_wood_frames")}
    L = ["# Checkpoint-restored (counterfactual) evaluation protocol", ""]
    sp = {s_: (int((split == s_).sum()), int(len(np.unique(seeds[split == s_])))) for s_ in ("train", "val", "test")}
    L.append("Partitions (tree-seed % 10, as for the random-action data): " + ", ".join(
        f"{k}: {v[0]} groups from {v[1]} seeds" for k, v in sp.items()) + ".")
    L.append("Models using counterfactual data: only 'fullcf' (random-action training rows + counterfactual "
             "TRAIN groups; checkpoint chosen on the common validation rows; Platt and theta from the random-action "
             "validation trees). All other models never see counterfactual data.")
    te = np.nonzero(split == "test")[0]
    res = dict(partitions=sp)

    def evaluate(lam_b=0.25, lam_k=1.0, contact=None, picks_only=False, tag="default"):
        con = Y["contact"] if contact is None else contact
        R = Y["success"] - lam_b * con - lam_k * Y["damage"] - 0.01 * Y["tau"]
        if picks_only:
            R = R[:, :3]
        Rs = np.concatenate([np.zeros((len(R), 1)), R], 1)
        oracle = Rs.max(1)
        ties = int(((Rs == oracle[:, None]).sum(1) > 1).sum())
        best = Rs.argmax(1) - 1
        best_ns = R.argmax(1)
        pol = _policies_on("cf", lam_b, lam_k, picks_only)
        pol["Detect-and-pick"] = [np.zeros(len(keys), int)]
        pol["Always skip"] = [np.full(len(keys), -1)]
        if "Selective detector" in pol and picks_only:
            pass
        out = {}
        for name, chs in pol.items():
            regs, rew, bar, skip, rep = [], [], [], [], []
            for ch in chs:
                r = np.where(ch < 0, 0.0, Rs[np.arange(len(Rs)), np.clip(ch, -1, Rs.shape[1] - 2) + 1])
                regs.append(oracle - r)
                ex = ch >= 0
                bar.append(float(np.mean((ch == best_ns)[te][ex[te]])) if ex[te].any() else float("nan"))
                skip.append(float(np.mean(~ex[te])))
                rep.append(float(np.mean(np.isin(ch[te], [3, 4]))))
            reg = np.mean(regs, 0)
            out[name] = dict(regret=reg, regret_ci=_cluster_diff(reg[te], np.zeros(len(te)), seeds[te], rng),
                             best_action_rate=float(np.mean(bar)), skip=float(np.mean(skip)),
                             repos=float(np.mean(rep)), per_seed_regret=[float(r_[te].mean()) for r_ in regs])
        meta = dict(ties=ties, oracle_skip=float(np.mean(best[te] < 0)), oracle_skip_all=float(np.mean(best < 0)),
                    n_test=int(len(te)))
        return out, meta

    def report(out, meta, title, refs):
        L.extend([f"## {title}", "",
                  f"Test groups {meta['n_test']}; groups with a tie for the oracle action {meta['ties']} "
                  f"(ties broken towards skip, then the lower action index); oracle = skip in "
                  f"{100 * meta['oracle_skip']:.1f}% of test groups.", "",
                  "| policy | regret [95% CI] | per training seed | best-action rate | skip % | reposition % |",
                  "|---|---|---|---|---|---|"])
        for name, o in out.items():
            c = o["regret_ci"]
            L.append(f"| {name} | {c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | "
                     + "/".join(f"{x:.3f}" for x in o["per_seed_regret"]) + f" | {o['best_action_rate']:.2f} | "
                     f"{100 * o['skip']:.1f} | {100 * o['repos']:.1f} |")
        L.append("")
        L.append("Paired regret differences (row minus column policy; tree-seed cluster bootstrap over test groups):")
        D_ = {}
        for a, b in refs:
            if a in out and b in out:
                r = _cluster_diff(out[a]["regret"][te], out[b]["regret"][te], seeds[te], rng)
                D_[f"{a} - {b}"] = r
                L.append(f"- {a} − {b}: {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], p={r['p']:.4f}")
        L.append("")
        return D_

    refs = [("World model (calibrated)", "Detect-and-pick"), ("World model (calibrated)", "Selective detector"),
            ("World model (calibrated)", "Always skip"), ("World model (uncalibrated)", "Detect-and-pick"),
            ("World model (uncalibrated)", "Selective detector"),
            ("World model (calibrated)", "GBM, two-step look-ahead (calibrated)"),
            ("World model (calibrated)", "GBM, no look-ahead (calibrated)"),
            ("World model (calibrated)", "World model, no look-ahead (calibrated)"),
            ("World model (calibrated)", "WM without future-state objectives (calibrated)"),
            ("World model + counterfactual data (calibrated)", "World model (calibrated)"),
            ("GBM, two-step look-ahead (calibrated)", "Selective detector")]
    out, meta = evaluate()
    res["default"] = dict(meta=meta, diffs=report(out, meta, "All six actions, one-step realized reward (as in the paper)", refs),
                          policies={k: {kk: vv for kk, vv in v.items() if kk != "regret"} for k, v in out.items()})
    out, meta = evaluate(picks_only=True)
    res["picks_only"] = dict(meta=meta, diffs=report(out, meta, "Picks and skip only (repositioning removed from oracle and policies)", refs),
                             policies={k: {kk: vv for kk, vv in v.items() if kk != "regret"} for k, v in out.items()})
    L += ["## Sensitivity to the contact definition (test groups, fixed decisions)", "",
          "| definition | contact rate per executed action (center/left/right/repos-L/repos-R) | regret WM-cal | D&P | selective | GBM2 | WM-cal rank |",
          "|---|---|---|---|---|---|---|"]
    cdres = {}
    for disp in (0.025, 0.05, 0.10):
        for fr in (1, 2, 5):
            con = (((Y["arm_wood_frames"] + Y["base_wood_frames"]) >= fr) & (Y["wood_disp"] >= disp)).astype(float)
            o, m = evaluate(contact=con)
            names = [n for n in o if n not in ("Always skip",)]
            means = {n: float(o[n]["regret"][te].mean()) for n in names}
            rank = 1 + sum(v < means.get("World model (calibrated)", np.inf) for v in means.values())
            g = lambda n: f"{means[n]:.3f}" if n in means else "-"
            L.append(f"| {disp * 100:g} cm, >= {fr} frames | " + "/".join(f"{100 * con[te][:, a].mean():.1f}" for a in range(5))
                     + f" | {g('World model (calibrated)')} | {g('Detect-and-pick')} | {g('Selective detector')} | "
                     f"{g('GBM, two-step look-ahead (calibrated)')} | {rank} of {len(means)} |")
            cdres[f"{disp}/{fr}"] = means
    res["contact_defs"] = cdres
    from revision2._common import WEIGHTS
    L += ["", "## Planner and evaluation under other penalty weights (theta re-selected on validation)", ""]
    wres = {}
    for wk, (lb, lk) in [("default", (0.25, 1.0))] + [(k, v) for k, v in WEIGHTS.items() if k != "default"]:
        o, m = evaluate(lam_b=lb, lam_k=lk)
        means = {n: float(o[n]["regret"][te].mean()) for n in o}
        wres[wk] = means
        L.append(f"- {wk} (lambda_b={lb}, lambda_k={lk}): " + "; ".join(f"{n} {v:.3f}" for n, v in sorted(means.items(), key=lambda z: z[1])))
    res["weights"] = wres
    open(out_path("cf.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("cf.json"), res)
    log(f"wrote {out_path('cf.md')}")


def offline(args):
    from owsim.eval_offline import binary_metrics
    from revision2._common import splits
    log = logger("analysis offline")
    table, arrs, tr, va, te, va_all = splits()
    L = ["# Offline prediction on the random-action test decisions (logged action)", "",
         "Detachment and success on pick attempts; contact and damage on all executed actions. Mean over "
         "training seeds where there are three.", ""]
    heads = [("detach", 0, True), ("success", 1, True), ("contact", 2, False), ("damage", 3, False)]
    act = table["action"].values
    models = {"World model (RGB-D + state), uncal.": [f"full_s{s}" for s in range(3)],
              "World model (RGB-D + state), cal.": [f"full_s{s}_cal" for s in range(3)],
              "WM without future-state objectives, cal.": [f"nodyn_s{s}_cal" for s in range(3)],
              "WM without future-state objectives, uncal.": [f"nodyn_s{s}" for s in range(3)],
              "No action input, cal.": [f"no_action_s{s}_cal" for s in range(3)],
              "GBM (state + action), uncal.": ["gbm"], "GBM (state + action), cal.": ["gbm_cal"]}
    res = {}
    L.append("| model | " + " | ".join(f"{h} AUROC / AP / Brier / ECE" for h, _, _ in heads) + " |")
    L.append("|---|" + "---|" * len(heads))
    for name, runs in models.items():
        per = {h: [] for h, _, _ in heads}
        for r in runs:
            d = _dump(r, "test")
            if d is None:
                continue
            idx, (P1, T1, P2, T2) = d
            a = act[idx]
            for h, k, pick_only in heads:
                m = np.isin(a, [0, 1, 2]) if pick_only else (a != 5)
                p = P1[np.arange(len(idx)), np.clip(a, 0, 4), k]
                per[h].append(binary_metrics(table[h].values[idx][m].astype(int), p[m]))
        if not per["damage"]:
            continue
        agg = {h: {q: float(np.mean([x[q] for x in v])) for q in ("auroc", "ap", "brier", "ece")} for h, v in per.items()}
        res[name] = agg
        L.append(f"| {name} | " + " | ".join(f"{agg[h]['auroc']:.3f} / {agg[h]['ap']:.3f} / {agg[h]['brier']:.3f} / {agg[h]['ece']:.3f}"
                                            for h, _, _ in heads) + " |")
    a = act[te]
    L.append("")
    L.append(f"Test base rates: damage per executed action {100 * table['damage'].values[te][a != 5].mean():.1f}%, "
             f"contact {100 * table['contact'].values[te][a != 5].mean():.1f}%, "
             f"success per pick {100 * table['success'].values[te][np.isin(a, [0, 1, 2])].mean():.1f}%.")
    nx = table["next_idx"].values
    trs = np.zeros(len(table), bool)
    trs[tr] = True
    ok = trs & (nx >= 0)
    ok[ok] &= act[nx[ok]] != 5
    names = ["center", "left", "right", "repos-L", "repos-R"]
    from collections import Counter
    c = Counter((names[act[i]], names[act[nx[i]]]) for i in np.nonzero(ok)[0])
    n_rep = sum(v for (x, y), v in c.items() if x.startswith("repos") and not y.startswith("repos"))
    L += ["", "## Two-step training pairs (consecutive non-skip decisions on the same fruit, training trees)", "",
          f"{int(ok.sum())} pairs of {len(tr)} training decisions; {n_rep} are a reposition followed by a pick; "
          f"{sum(v for (x, y), v in c.items() if not x.startswith('repos'))} start with a (failed) pick.", ""]
    L.append("first action -> next action: " + ", ".join(f"{x}->{y} {v}" for (x, y), v in sorted(c.items())))
    res["pairs"] = dict(n=int(ok.sum()), n_train=int(len(tr)), repos_pick=int(n_rep),
                        counts={f"{x}->{y}": int(v) for (x, y), v in c.items()})
    g = read_json(os.path.join(RESULTS, "revision2", "gbm", "fit.json"))
    if g:
        L += ["", f"GBM fit: one-step {g['fit_s_one']:.0f} s, two-step {g['fit_s_two']:.0f} s on CPU; model file "
              f"{g['model_mb']:.1f} MB; {g['latency_ms_cpu']:.1f} ms per decision on one CPU core-set; "
              f"two-step pairs {g['n_pairs']} ({g['n_pairs_after_repos']} after a reposition)."]
        res["gbm_fit"] = g
    for s_ in range(3):
        m = read_json(os.path.join(RESULTS, "revision2", "nodyn", "root", "runs", f"full_s{s_}", "meta.json"))
        h = read_json(os.path.join(RESULTS, "revision2", "nodyn", "root", "runs", f"full_s{s_}", "history.json"))
        if m:
            L.append(f"no-dyn seed {s_}: {len(h or [])} epochs, best epoch {m['best_epoch']}, {m['train_seconds'] / 60:.1f} min")
    for s_ in range(3):
        m = read_json(os.path.join(RESULTS, "runs", f"full_s{s_}", "meta.json"))
        L.append(f"paper full seed {s_}: best epoch {m['best_epoch']}, {m['train_seconds'] / 60:.1f} min, {m['params'] / 1e6:.2f} M params")
    open(out_path("offline.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("offline.json"), res)
    log(f"wrote {out_path('offline.md')}")


def cf2(args):
    from revision2.cf2 import SEQS, groups_from_table
    from revision2._common import select_theta, reward_cols, GRID, r2dir
    from revision2.models import scores_from_preds
    from revision2.prep import RS_GRID
    from owsim.dataset import load
    log = logger("analysis cf2")
    rng = np.random.default_rng(5)
    _init_val()
    ddir = os.path.join(RESULTS, "revision2", "cf2", "dataset")
    if not os.path.exists(os.path.join(ddir, "table.csv")):
        log("no two-step counterfactual dataset")
        return
    table, _ = load(ddir)
    keys, G = groups_from_table(table)
    n = len(keys)
    seeds = np.array([table["seed"].values[G[k][(0, 0)]] for k in keys])
    rw = table["reward"].values.astype(float)
    val = lambda q, st: np.array([rw[G[k][(q, st)]] if (q, st) in G[k] else np.nan for k in keys])
    r1 = np.stack([val(q, 0) for q in (1, 2, 3)], 1)
    rrep = np.stack([val(q, 0) for q in (4, 7)], 1)
    r2 = np.stack([np.stack([val(q, 1) for q in (4, 5, 6)], 1), np.stack([val(q, 1) for q in (7, 8, 9)], 1)], 1)
    has2 = ~np.isnan(r2)
    r2z = np.where(has2, r2, 0.0)
    best_after = np.maximum(0.0, r2z.max(2))
    V_oracle_rep = rrep + best_after
    Vfirst = np.concatenate([np.zeros((n, 1)), r1, V_oracle_rep], 1)
    oracle = Vfirst.max(1)
    L = ["# Two-step checkpoint-restored evaluation of repositioning", "",
         f"{n} complete groups from {len(np.unique(seeds))} new tree seeds (400000+, never used for training, "
         f"selection or calibration). Each group: skip, three picks, and each reposition followed by each of the "
         f"three picks, all from the same restored state. Value of a reposition = realized reward of the move + "
         f"realized reward of the following pick (the robot may also skip after the move).", "",
         f"Second decision available after the move in {100 * has2[:, :, 0].mean():.1f}% of reposition branches "
         f"(otherwise the move detached the fruit or failed; its value is then the move's reward alone).", ""]
    mean_ci = lambda x: _cluster_diff(x, np.zeros_like(x), seeds, rng)
    L += ["| first action | mean value [95% CI] | oracle-best share |", "|---|---|---|"]
    names = ["skip", "pick-center", "pick-left", "pick-right", "repos-left (+best pick)", "repos-right (+best pick)"]
    ob = Vfirst.argmax(1)
    res = {}
    for j, nm in enumerate(names):
        c = mean_ci(Vfirst[:, j])
        res[nm] = dict(c, best_share=float((ob == j).mean()))
        L.append(f"| {nm} | {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] | {100 * (ob == j).mean():.1f}% |")
    for j, nm in enumerate(["repos-left", "repos-right"]):
        for k, pk in enumerate(["center", "left", "right"]):
            c = mean_ci(rrep[:, j] + r2z[:, j, k])
            L.append(f"| {nm} -> {pk} (fixed) | {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] | |")
    d_rep = np.maximum(V_oracle_rep.max(1), 0) - np.maximum(r1.max(1), 0)
    L += ["", f"A reposition sequence is strictly better than every immediate pick and skip in "
              f"{100 * (V_oracle_rep.max(1) > np.maximum(r1.max(1), 0)).mean():.1f}% of groups; in those groups it adds "
              f"{d_rep[V_oracle_rep.max(1) > np.maximum(r1.max(1), 0)].mean():+.3f} reward on average.", ""]
    res["repos_better_share"] = float((V_oracle_rep.max(1) > np.maximum(r1.max(1), 0)).mean())
    tv = _VAL["table"]
    rv = reward_cols(tv, 0.25, 1.0)

    def model_policy(model, gamma):
        v, x0 = _dump(model, "val"), _dump(model, "cf2_s0")
        if v is None or x0 is None:
            return None
        th = select_theta(_VAL["tv_of"](v[0]), scores_from_preds(*v[1], gamma=gamma), reward=rv[_VAL["pos_of"](v[0])])["theta"]
        S0 = scores_from_preds(*x0[1], gamma=gamma)
        a0 = np.where(S0.max(1) < th, -1, S0.argmax(1))
        S1 = []
        for q in (4, 7):
            x1 = _dump(model, f"cf2_s1q{q}")
            S1.append(scores_from_preds(*x1[1], gamma=gamma)[:, :3])
        return a0, S1, th, S0

    def realized(a0, S1, th):
        out = np.zeros(n)
        second = np.full(n, -2)
        for i in range(n):
            a = a0[i]
            if a < 0:
                continue
            if a <= 2:
                out[i] = r1[i, a]
                continue
            j = a - 3
            out[i] = rrep[i, j]
            if has2[i, j].any():
                p = int(S1[j][i].argmax())
                if S1[j][i].max() >= th and has2[i, j, p]:
                    out[i] += r2[i, j, p]
                    second[i] = p
                else:
                    second[i] = -1
        return out, second

    pols = {}
    for nm, mdl, gm in [("World model (calibrated)", "full_s{}_cal", 0.95), ("World model, no look-ahead (calibrated)", "full_s{}_cal", 0.0),
                        ("World model (uncalibrated)", "full_s{}", 0.95), ("World model + counterfactual data (calibrated)", "fullcf_s{}_cal", 0.95),
                        ("WM without future-state objectives (calibrated)", "nodyn_s{}_cal", 0.0)]:
        vals, reps = [], []
        for s_ in range(3):
            r_ = model_policy(mdl.format(s_), gm)
            if r_ is None:
                continue
            a0, S1, th, S0 = r_
            v_, _ = realized(a0, S1, th)
            vals.append(v_)
            reps.append(float(np.isin(a0, [3, 4]).mean()))
        if vals:
            pols[nm] = dict(value=np.mean(vals, 0), repos=float(np.mean(reps)))
    for nm, gm in [("GBM, two-step look-ahead (calibrated)", 0.95), ("GBM, no look-ahead (calibrated)", 0.0)]:
        r_ = model_policy("gbm_cal", gm)
        if r_:
            a0, S1, th, S0 = r_
            pols[nm] = dict(value=realized(a0, S1, th)[0], repos=float(np.isin(a0, [3, 4]).mean()))
    rsx = os.path.join(RESULTS, "revision2", "dumps", "rs__cf2_s0.npz")
    if os.path.exists(rsx):
        d = np.load(rsx)
        rsel = read_json(os.path.join(RESULTS, "extras", "reactive_select.json"))
        sc = d["success"] - 0.25 * d["contact"] - d["damage"] - 0.01 * float(d["tau"])
        pols["Selective detector"] = dict(value=np.where(sc >= float(rsel["theta"]), r1[:, 0], 0.0), repos=0.0)
    pols["Detect-and-pick"] = dict(value=r1[:, 0], repos=0.0)
    pols["Always skip"] = dict(value=np.zeros(n), repos=0.0)
    L += ["## Policies (value of the first decision, including the follow-up pick after a move)", "",
          "| policy | regret vs two-step oracle [95% CI] | value | reposition % |", "|---|---|---|---|"]
    for nm, p_ in pols.items():
        c = mean_ci(oracle - p_["value"])
        p_["regret"] = c
        L.append(f"| {nm} | {c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | {p_['value'].mean():+.3f} | {100 * p_['repos']:.1f} |")
    L.append("")
    for a, b in [("World model (calibrated)", "World model, no look-ahead (calibrated)"),
                 ("World model (calibrated)", "Detect-and-pick"), ("World model (calibrated)", "Selective detector"),
                 ("World model (calibrated)", "GBM, two-step look-ahead (calibrated)"),
                 ("GBM, two-step look-ahead (calibrated)", "GBM, no look-ahead (calibrated)"),
                 ("World model (calibrated)", "WM without future-state objectives (calibrated)")]:
        if a in pols and b in pols:
            r_ = _cluster_diff(oracle - pols[a]["value"], oracle - pols[b]["value"], seeds, rng)
            res[f"{a} - {b}"] = r_
            L.append(f"- regret {a} − {b}: {r_['mean']:+.3f} [{r_['lo']:+.3f}, {r_['hi']:+.3f}], p={r_['p']:.4f}")
    L += ["", "## Look-ahead accuracy: predicted vs realized value of each reposition sequence", ""]
    for nm, mdl in [("World model (calibrated)", "full_s0_cal"), ("GBM two-step (calibrated)", "gbm_cal")]:
        x0 = _dump(mdl, "cf2_s0")
        if x0 is None:
            continue
        P1, T1, P2, T2 = x0[1]
        pr1 = P1[..., 1] - 0.25 * P1[..., 2] - P1[..., 3] - 0.01 * T1
        pr2 = P2[..., 1] - 0.25 * P2[..., 2] - P2[..., 3] - 0.01 * T2
        pred = pr1[:, 3:5][:, :, None] + pr2
        real = rrep[:, :, None] + r2z
        ok = np.broadcast_to(has2, pred.shape)
        cc = float(np.corrcoef(pred[ok], real[ok])[0, 1])
        conc = []
        for i in range(n):
            pv, rv_ = pred[i].ravel(), real[i].ravel()
            m_ = has2[i].ravel()
            pv, rv_ = pv[m_], rv_[m_]
            num = den = 0
            for a in range(len(pv)):
                for b in range(a + 1, len(pv)):
                    if rv_[a] != rv_[b]:
                        den += 1
                        num += (pv[a] - pv[b]) * (rv_[a] - rv_[b]) > 0
            if den:
                conc.append(num / den)
        L.append(f"- {nm}: mean predicted {pred[ok].mean():+.3f} vs realized {real[ok].mean():+.3f}; correlation {cc:.3f}; "
                 f"within-state concordance over the six move->pick sequences {np.mean(conc):.3f} ({len(conc)} groups)")
        res[f"lookahead/{nm}"] = dict(pred=float(pred[ok].mean()), real=float(real[ok].mean()), corr=cc, conc=float(np.mean(conc)))
    res["policies"] = {k: dict(regret=v["regret"], repos=v["repos"], value=float(v["value"].mean())) for k, v in pols.items()}
    res["n_groups"], res["n_seeds"] = n, int(len(np.unique(seeds)))
    open(out_path("cf2.md"), "w").write("\n".join(L) + "\n")
    write_json(out_path("cf2.json"), res)
    log(f"wrote {out_path('cf2.md')}")


def replicates(args):
    log = logger("analysis replicates")
    rng = np.random.default_rng(5)
    D, _ = table5_runs()
    e1 = lambda c: _load(os.path.join(RESULTS, "revision", "e1_noise", "jobs", f"e1__clean__{c}__*.json"))
    WM = {"Table 5": D["World model, calibrated"], "noise-free cell": e1("wm_full_cal"), "re-run": rv2_group("wmcal_rep")}
    DP = {"Table 5": D["Detect-and-pick"], "noise-free cell": e1("detect_and_pick")}
    qs = [("harvest_success", 1), ("contact_rate", 1), ("damage_rate", 1), ("skip_rate", 1), ("throughput", 3),
          ("safe_return", 3)]
    L = ["# Run-to-run variability (same controller, same 16 seeds)", ""]
    J = {"pairs": {}, "sd": {}, "pooled": {}}
    for cname, runs in (("World model, calibrated", WM), ("Detect-and-pick", DP)):
        L.append(f"## {cname}: " + ", ".join(f"{k} (n={len(v)})" for k, v in runs.items()))
        L.append("")
        L.append("| run | " + " | ".join(q for q, _ in qs) + " |")
        L.append("|---|" + "---|" * len(qs))
        for k, v in runs.items():
            L.append(f"| {k} | " + " | ".join(fmt_ci(boot_ci([d['metrics'][q] for d in v.values()], rng), dd) for q, dd in qs) + " |")
        L.append("")
        ks = list(runs)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                row = {q: paired_vals({s: d["metrics"][q] for s, d in runs[ks[i]].items()},
                                      {s: d["metrics"][q] for s, d in runs[ks[j]].items()}, rng) for q, _ in qs}
                J["pairs"][f"{cname}: {ks[i]} - {ks[j]}"] = row
                L.append(f"- {ks[i]} − {ks[j]}: " + "; ".join(f"{q} {fmt_p(row[q], dd)}" for q, dd in qs))
        seeds = sorted(set.intersection(*[set(v) for v in runs.values()]))
        sd = {}
        for q, _ in qs:
            M = np.array([[runs[k][s]["metrics"][q] for k in ks] for s in seeds], float)
            sd[q] = float(np.sqrt(np.nanmean(np.nanvar(M, axis=1, ddof=1))))
        J["sd"][cname] = sd
        L.append("- within-seed run-to-run SD: " + ", ".join(f"{q} {v:.3f}" for q, v in sd.items()))
        L.append("")
    seeds = sorted(set.intersection(*[set(v) for v in WM.values()]))
    pooled = {s: {q: float(np.mean([WM[k][s]["metrics"][q] for k in WM])) for q, _ in qs} for s in seeds}
    J["pooled_mean"] = {q: boot_ci([pooled[s][q] for s in seeds], rng) for q, _ in qs}
    L.append("## Per-seed mean of the three calibrated-planner runs")
    L.append("")
    L.append("| " + " | ".join(f"{q} {fmt_ci(J['pooled_mean'][q], dd)}" for q, dd in qs) + " |")
    L.append("")
    others = {"Detect-and-pick (Table 5)": D["Detect-and-pick"], "Reactive retry": D["Reactive retry"],
              "Selective detector": D["Selective detector"], "World model, uncalibrated": D["World model, uncalibrated"],
              "GBM, two-step look-ahead": rv2_group("gbm2_val"), "GBM, no look-ahead": rv2_group("gbm1_val"),
              "WM-cal, no look-ahead (gamma=0)": rv2_group("nolook"), "WM without future-state objectives": rv2_group("nodyn")}
    for name, runs in others.items():
        if not runs:
            continue
        row = {q: paired_vals({s: pooled[s][q] for s in seeds}, {s: d["metrics"][q] for s, d in runs.items()}, rng)
               for q, _ in qs}
        J["pooled"][name] = row
        L.append(f"- **WM-cal (3-run mean) − {name}**: " + "; ".join(f"{q} {fmt_p(row[q], dd)}" for q, dd in qs))
    write_json(out_path("replicates.json"), J)
    open(out_path("replicates.md"), "w").write("\n".join(L) + "\n")
    log(f"wrote {out_path('replicates.md')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["failures", "table5", "matched", "closed", "offline", "cf", "cf2", "replicates", "all"])
    a = ap.parse_args()
    F = {"failures": failures, "table5": table5}
    for k, f in F.items():
        if a.what in (k, "all"):
            f(a)
    for k in ("matched", "closed", "offline", "cf", "cf2", "replicates"):
        if a.what in (k, "all") and k in globals():
            globals()[k](a)


if __name__ == "__main__":
    main()
