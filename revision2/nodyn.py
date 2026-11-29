from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def compute_losses_nodyn(model, D, idx, mean, std, pos_w, augment):
    import torch
    import torch.nn.functional as F
    from owsim.train import ens_bce
    g, c, s, vg, vc = D.obs(model, "pre", idx, mean, std, augment)
    h = model.encode(g, c, s, vg, vc)
    h1 = model.step(h, D.action[idx])
    lb_all, lc = model.heads_all(h1)
    lb, _ = model.heads(h1)
    l_bin = ens_bce(lb_all, D.yb[idx], pos_w)
    yc = D.yc[idx]
    m = torch.isfinite(yc)
    l_cont = F.smooth_l1_loss(lc.float()[m], yc[m]) if m.any() else lc.sum() * 0
    total = l_bin + 0.5 * l_cont
    parts = dict(bin=l_bin.item(), cont=l_cont.item(), dep=0.0, lat=0.0, two=0.0)
    return total, parts, torch.sigmoid(lb.float())


def train_one(args):
    import owsim.train as T
    T.compute_losses = compute_losses_nodyn
    _lc = T.load_config

    def _load_config(name):
        c = _lc(name)
        c["train"]["max_minutes"] = max(float(c["train"].get("max_minutes", 35)), 180.0)
        return c
    T.load_config = _load_config
    sys.argv = ["owsim.train", "--config", args.config, "--variant", "full", "--seed", str(args.seed),
                "--device", "cuda"]
    T.main()


def calibrate(args):
    import glob
    import torch
    from owsim.common import RESULTS
    from owsim.common import logger
    from owsim.dataset import load
    from owsim.extras import fit_calibration, _splits, _finite_rows
    log = logger("nodyn calib")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table, arrs = load(os.environ["OW_DATASET_DIR"])
    arrs = dict(arrs)
    arrs["__action"] = table["action"].values.astype(np.int64)
    tr, va, te, va_all = (_finite_rows(arrs, x) for x in _splits(table))
    runs = sorted(glob.glob(os.path.join(RESULTS, "runs", "full_s*")))
    fit_calibration(table, arrs, tr, va, te, va_all, dev, log, run_dirs=runs)


def all_(args):
    from owsim.common import RESULTS, logger
    log = logger("nodyn")
    root = os.path.join(RESULTS, "revision2", "nodyn", "root")
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    logs = os.path.join(RESULTS, "revision2", "logs")
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, OW_RESULTS=root, OW_DATASET_DIR=os.path.join(RESULTS, "dataset"),
               PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
    procs = []
    for s in (0, 1, 2):
        if os.path.exists(os.path.join(root, "runs", f"full_s{s}", "meta.json")):
            continue
        f = open(os.path.join(logs, f"nodyn_train_s{s}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "revision2.nodyn", "train_one", "--seed", str(s),
                                       "--config", args.config], cwd=HERE, env=env, stdout=f,
                                      stderr=subprocess.STDOUT))
        time.sleep(5)
    for p in procs:
        p.wait()
    for s in (0, 1, 2):
        if not os.path.exists(os.path.join(root, "runs", f"full_s{s}", "meta.json")):
            raise SystemExit(f"no-dyn seed {s} did not train - see {logs}/nodyn_train_s{s}.log")
    f = open(os.path.join(logs, "nodyn_calib.log"), "a")
    rc = subprocess.call([sys.executable, "-m", "revision2.nodyn", "calibrate"], cwd=HERE, env=env,
                         stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"calibration failed - see {logs}/nodyn_calib.log")
    log("trained and calibrated 3 no-dyn runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "train_one", "calibrate"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="full")
    args = ap.parse_args()
    {"all": all_, "train_one": train_one, "calibrate": calibrate}[args.mode](args)


if __name__ == "__main__":
    main()
