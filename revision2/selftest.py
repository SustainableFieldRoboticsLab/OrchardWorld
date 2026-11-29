from __future__ import annotations

import os

import numpy as np


def main():
    import torch
    from owsim.common import RESULTS, logger, read_json
    from owsim.model import load_run, prep_images, plan_scores
    from revision2._common import splits, select_theta
    from revision2.models import predict_all, scores_from_preds
    log = logger("rv2 selftest")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table, arrs, tr, va, te, va_all = splits()
    n = int(os.environ.get("OW_RV2_LIMIT", "0")) or len(va_all)
    idx = va_all[:n]
    ok = True
    for cal in (False, True):
        model, meta = load_run(os.path.join(RESULTS, "runs", "full_s0"), dev, calibrated=cal)
        preds = predict_all(model, meta, arrs, idx, dev)
        S_new = scores_from_preds(*preds)
        S_ref = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                j = idx[i:i + 256]
                T = lambda k, dt=None: torch.as_tensor(np.array(arrs[k][j]), device=dev, dtype=dt)
                g, c = prep_images(model, T("pre_g_rgb"), T("pre_g_dep", torch.float32), T("pre_c_rgb"),
                                   T("pre_c_dep", torch.float32), T("pre_uv", torch.float32))
                s = (T("pre_state", torch.float32) - meta["state_mean_t"]) / meta["state_std_t"]
                S_ref.append(plan_scores(model, model.encode(g, c, s)).float().cpu().numpy())
        S_ref = np.concatenate(S_ref)
        err = float(np.abs(S_new - S_ref).max())
        good = err < 1e-4
        ok &= good
        log(f"[{'OK' if good else 'FAIL'}] scores vs owsim.model.plan_scores (calibrated={cal}): max |diff| {err:.2e}")
        if cal and n == len(va_all):
            th = select_theta(table.iloc[idx], S_new)["theta"]
            paper = read_json(os.path.join(RESULTS, "runs", "full_s0", "policy_cal.json"))["theta"]
            good = abs(th - paper) < 1e-9
            ok &= good
            log(f"[{'OK' if good else 'FAIL'}] calibrated theta recomputed {th:+.3f} vs paper {paper:+.3f}")
    from collections import Counter
    from revision2.closed_loop import build_jobs
    c = Counter(j["group"] for j in build_jobs())
    log(f"[OK] {sum(c.values())} closed-loop jobs: {dict(c)}")
    if not ok:
        raise SystemExit("selftest FAILED - do not start the long run; send the log")
    log("selftest passed")


if __name__ == "__main__":
    main()
