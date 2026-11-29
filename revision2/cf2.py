from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

from owsim.common import RESULTS, load_config, logger, write_json, read_json, device_name, split_of
from owsim.decision_picker import DecisionPicker, SKIP
from revision2._common import r2dir

SEQS = [(SKIP,), (0,), (1,), (2,), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2)]
SEED_BASE = 400000


class _Fixed:
    def __init__(self):
        self.a = 0

    def decide(self, picker, obs):
        return self.a, dict(p=1.0)


class TwoStepPicker(DecisionPicker):
    _snap_exclude = ("cf", "idx", "seqs", "_sink_inner", "n_groups", "cf_policy", "done_groups")

    def __init__(self, batch, env, sink, ik, rng, idx, seqs=SEQS):
        self.cf_policy = _Fixed()
        super().__init__(batch, env, self.cf_policy, sink, ik, rng, max_decisions=1)
        self.idx = idx
        self.seqs = list(seqs)
        self.cf = None
        self.n_groups = 0
        self.done_groups = []
        self._sink_inner = sink
        self.sink = self._tagged_sink

    def _tagged_sink(self, rec):
        if self.cf is not None:
            rec["cf_group"] = int(self.cf["gid"])
            rec["cf_branch"] = int(10 * self.cf["k"] + self.cf["step"])
        else:
            rec["cf_group"], rec["cf_branch"] = -1, -1
        self._sink_inner(rec)

    def _decide(self, obs):
        from owsim.snapshot import EnvSnapshot
        cf = self.cf
        if cf is not None and (self.tgt is None or self.tgt["uid"] != cf["uid"]
                               or cf["step"] + 1 >= len(self.seqs[cf["k"]])):
            self.cf = None
            self.max_decisions = 1
        if self.cf is None:
            tg = self.tgt
            if tg is None or tg["n_dec"] >= 1 or bool(self.apples.detached[tg["gt_glob"]]):
                self._end_target()
                return
            self.n_groups += 1
            self.max_decisions = 1
            self.cf = dict(gid=self.n_groups, uid=self.tgt["uid"], k=0, step=0, obs=obs,
                           snap=EnvSnapshot(self.B, self.idx, self.env, self))
            self._start_seq()
            return
        self.cf["step"] += 1
        self.cf_policy.a = self.seqs[self.cf["k"]][self.cf["step"]]
        DecisionPicker._decide(self, obs)

    def _start_seq(self):
        seq = self.seqs[self.cf["k"]]
        self.cf["step"] = 0
        self.max_decisions = len(seq)
        self.policy = self.cf_policy
        self.cf_policy.a = seq[0]
        DecisionPicker._decide(self, self.cf["obs"])

    def _finish_action(self, obs_post, skipped=False):
        DecisionPicker._finish_action(self, obs_post, skipped)
        cf = self.cf
        if cf is None:
            return
        if self.act is not None and self.act.get("end_frame") is None:
            return
        cf["k"] += 1
        cf["snap"].restore(self.B, self.idx, self)
        if cf["k"] < len(self.seqs):
            self._start_seq()
        else:
            self.done_groups.append(int(cf["gid"]))
            self.cf = None
            self.max_decisions = 1
            self._end_target()


def worker(args):
    from owsim.rollout import run_batch, save_records
    from owsim.snapshot import EnvIndex
    cfg = load_config(args.config)
    cc = dict(cfg["collect"])
    cc.update(cfg.get("counterfactual", {}).get("collect", {}))
    wid, nw = args.worker_id, args.n_workers
    log = logger(f"cf2 w{wid}")
    out = r2dir("cf2", "shards")
    rng = np.random.default_rng(40011 + wid)
    k = -1
    est = None
    n_batches = 0
    while True:
        k += 1
        seed = SEED_BASE + k * nw + wid
        shard = os.path.join(out, f"b{seed}.npz")
        if os.path.exists(shard):
            continue
        remaining = args.deadline - time.time()
        if remaining < 90 or (est is not None and remaining < 0.35 * est) or n_batches >= args.max_batches:
            break
        fol = float(rng.choice(cc["foliage"]))
        app = int(rng.choice(cc["apples"]))
        az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(35, 80))
        spec = dict(seed=seed, split=split_of(seed), num_envs=int(args.num_envs or cc["num_envs"]), foliage=fol,
                    apples=app,
                    light_dir=(-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)),
                    light_el=math.degrees(el), shadows=False, frames=int(args.frames),
                    device=device_name(), max_decisions=1, counterfactual=True)
        holder = {"pickers": []}

        def factory(B, e, sink, ik, rng_, _h=holder):
            if "idx" not in _h:
                _h["idx"] = EnvIndex(B)
            p = TwoStepPicker(B, e, sink, ik, rng_, _h["idx"])
            _h["pickers"].append(p)
            return p

        log(f"batch seed={seed} foliage={fol} apples={app}")
        t0 = time.time()
        try:
            records, summary = run_batch(spec, None, log=log, deadline=args.deadline, picker_factory=factory)
        except Exception:
            import traceback
            log("batch failed:\n" + traceback.format_exc())
            continue
        done = {(p.env, g) for p in holder["pickers"] for g in p.done_groups}
        records = [r for r in records if (r["env"], r["cf_group"]) in done]
        summary["n_groups_complete"] = len(done)
        save_records(shard, records, summary)
        dt = time.time() - t0
        est = dt if est is None else 0.7 * est + 0.3 * dt
        n_batches += 1
        log(f"  -> {len(done)} complete groups ({len(records)} rows), status={summary['status']}, wall {dt:.0f}s")


def collect(args):
    from owsim.launch import gpus, spawn, wait_all
    log = logger("cf2 collect")
    st_path = os.path.join(r2dir("cf2"), "deadline.json")
    st = read_json(st_path)
    if st and time.time() >= st["deadline"]:
        log("collection deadline already passed (delete results/revision2/cf2/deadline.json to collect more)")
        return
    deadline = st["deadline"] if st else time.time() + 3600.0 * args.hours
    G = gpus()
    n = len(G) * args.workers_per_gpu
    write_json(st_path, dict(deadline=deadline, workers=n, gpus=G))
    procs = []
    for i in range(n):
        cmd = [sys.executable, "-m", "revision2.cf2", "worker", "--config", args.config, "--worker-id", str(i),
               "--n-workers", str(n), "--deadline", str(deadline), "--max-batches", str(args.max_batches)]
        cmd += ["--frames", str(args.frames)]
        procs.append(spawn(cmd, G[i % len(G)], os.path.join(r2dir("logs"), f"cf2_w{i:02d}.log")))
        time.sleep(2.0)
    log(f"{n} two-step counterfactual workers on GPUs {G}; deadline {time.ctime(deadline)}")
    wait_all(procs, log)


def groups_from_table(table):
    G = {}
    for i, (sh, e, g, b) in enumerate(zip(table["shard"], table["env"], table["cf_group"], table["cf_branch"])):
        if g >= 0:
            G.setdefault((int(sh), int(e), int(g)), {})[(int(b) // 10, int(b) % 10)] = i
    G = {k: v for k, v in G.items() if all((s, 0) in v for s in range(len(SEQS)))}
    return sorted(G), G


def dataset(args):
    from owsim.dataset import build
    from revision2._common import set_flag
    from owsim.dataset import load
    n = sum(int(read_json(f, {}).get("n_groups_complete", 0)) for f in glob.glob(os.path.join(r2dir("cf2", "shards"), "b*.json")))
    if n == 0:
        raise SystemExit("cf2: no complete two-step group was collected - send results/revision2*/logs/cf2_w*.log")
    stats = build(out_dir=r2dir("cf2", "dataset"), shard_dirs=[r2dir("cf2", "shards")])
    keys, _ = groups_from_table(load(r2dir("cf2", "dataset"))[0])
    logger("cf2 dataset")(f"{len(keys)} complete two-step groups")
    set_flag("cf2_collect", dict(n_groups=len(keys), n_rows=stats["n_decisions"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "worker", "dataset"])
    ap.add_argument("--config", default="full")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--workers-per-gpu", type=int, default=6)
    ap.add_argument("--num-envs", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--max-batches", type=int, default=10 ** 9)
    ap.add_argument("--frames", type=int, default=9000)
    args = ap.parse_args()
    {"collect": collect, "worker": worker, "dataset": dataset}[args.mode](args)


if __name__ == "__main__":
    main()
