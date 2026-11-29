from __future__ import annotations

import argparse
import glob
import os
import tarfile
import time
from collections import Counter

from owsim.common import RESULTS, logger, read_json
from revision2._common import r2dir, has_flag

STAGES = ["prep_fast", "prep_nodyn", "cf2_collect", "cf2_dump"]


def _stage_done(s):
    return has_flag(s) or (s.startswith("cf2") and has_flag("cf2_failed"))


def retry_failed(log=print):
    import shutil
    jd = r2dir("jobs")
    bad = [f for f in glob.glob(os.path.join(jd, "*.json")) if "error" in (read_json(f) or {})]
    if bad:
        fd = r2dir("jobs_failed")
        for f in bad:
            shutil.move(f, os.path.join(fd, f"{os.path.basename(f)[:-5]}__{int(time.time())}.json"))
        log(f"{len(bad)} failed job(s) will be re-run (old results in {fd})")


def status(log=print):
    from revision2.closed_loop import build_jobs
    J = build_jobs()
    done, err = Counter(), Counter()
    for j in J:
        d = read_json(os.path.join(r2dir("jobs"), j["id"] + ".json"))
        if d is not None:
            (err if "error" in d else done)[j["group"]] += 1
    tot = Counter(j["group"] for j in J)
    log("stages: " + ", ".join(f"{s}={'done' if has_flag(s) else ('FAILED' if _stage_done(s) else '-')}"
                               for s in STAGES))
    for g in tot:
        log(f"  {g:10s} {done[g]:3d}/{tot[g]:3d} done" + (f", {err[g]} failed" if err[g] else ""))
    n_done = sum(done.values()) + sum(err.values())
    log(f"closed loop: {n_done}/{len(J)} finished ({sum(err.values())} failed)")
    return n_done == len(J) and all(_stage_done(s) for s in STAGES)


def pack(log=print):
    root = os.path.dirname(RESULTS)
    out = os.path.join(root, f"revision2_results_{time.strftime('%Y%m%d_%H%M')}.tgz")
    base = r2dir()

    def keep(ti):
        p = ti.name
        if any(x in p for x in ("/claims_", "/shards/", "/root/runs/")) and not p.endswith(".json"):
            return None
        if "/cf2/dataset/" in p and p.endswith(".npy"):
            return None
        return ti
    with tarfile.open(out, "w:gz") as tf:
        tf.add(base, arcname="results/revision2", filter=keep)
    log(f"packed {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["status", "wait", "pack", "retry_failed"])
    args = ap.parse_args()
    log = logger("rv2")
    if args.mode == "status":
        status(log)
    elif args.mode == "retry_failed":
        retry_failed(log)
    elif args.mode == "pack":
        pack(log)
    else:
        while not status(lambda m: None):
            time.sleep(300)
        status(log)
        pack(log)


if __name__ == "__main__":
    main()
