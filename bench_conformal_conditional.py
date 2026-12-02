#!/usr/bin/env python3
"""Round 14: conditional-coverage audit of conformal prediction sets.

Marginal coverage (round 13) guaranteed 12/12 arms. This asks the harder question:
does coverage hold WITHIN subgroups (by class, by confidence bin)?
Distribution-free theory (Vovk 2012 / Lei&Wasserman 2014) says nontrivial
finite-sample conditional coverage is impossible -- so we expect some subgroup
collapse and report it honestly rather than hide it.

Reuses bench_conformal's scoring functions; no retraining.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_conformal import (  # noqa: E402
    conformal_threshold, predict_sets_thr, predict_sets_aps,
    build_imaging_probs, build_mol_probs,
)

CONF_BINS = [(0.0, 0.7), (0.7, 0.9), (0.9, 1.01)]
SUBGROUP_TOL = 0.10  # relaxed vs marginal 0.03: subgroups are small (binomial SE high)


def subgroup_coverage(pred: np.ndarray, y: np.ndarray, probs: np.ndarray):
    covered = pred[np.arange(len(y)), y].astype(bool)
    conf = probs.max(axis=1)
    groups = {}
    for lab in sorted(set(y.tolist())):
        m = y == lab
        groups[f"class_{lab}"] = covered[m]
    for lo, hi in CONF_BINS:
        m = (conf >= lo) & (conf < hi)
        groups[f"conf_{lo}_{hi}"] = covered[m]
    return {k: {"n": int(v.size), "coverage": float(v.mean()) if v.size else None}
            for k, v in groups.items()}


def evaluate_arm(probs, y, alpha, seed=42, forced_split=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    if forced_split is None:
        perm = rng.permutation(n)
        n_calib = int(n * 0.5)
        calib, test = perm[:n_calib], perm[n_calib:]
    else:
        calib, test = forced_split
    pc, yc = probs[calib], y[calib]
    pt, yt = probs[test], y[test]

    # THR
    thr_scores = 1.0 - pc[np.arange(len(yc)), yc]
    q_thr = conformal_threshold(thr_scores, alpha)
    pred_thr = predict_sets_thr(pt, q_thr)

    # APS (same construction as bench_conformal.split_conformal)
    order = np.argsort(-pc, axis=1)
    sorted_p = np.take_along_axis(pc, order, axis=1)
    Uc = rng.uniform(0.0, 1.0, size=len(yc))
    cum = np.cumsum(sorted_p, axis=1)
    cum_before = cum - sorted_p
    scores_c = cum_before + Uc[:, None] * sorted_p
    true_pos = np.argmax(order == yc[:, None], axis=1)
    aps_scores = scores_c[np.arange(len(yc)), true_pos]
    q_aps = conformal_threshold(aps_scores, alpha)
    pred_aps = predict_sets_aps(pt, q_aps, rng)

    nominal = 1 - alpha
    floor = nominal - SUBGROUP_TOL
    def summarize(pred, q):
        sg = subgroup_coverage(pred, yt, pt)
        fails = [k for k, v in sg.items() if v["n"] >= 10 and v["coverage"] is not None
                 and v["coverage"] < floor]
        return {"q": q, "marginal_coverage": float(pred[np.arange(len(yt)), yt].mean()),
                "subgroups": sg, "collapsed_subgroups": fails,
                "conditional_ok": len(fails) == 0}
    return {"alpha": alpha, "nominal": nominal, "subgroup_floor": floor,
            "n_test": len(test), "thr": summarize(pred_thr, q_thr),
            "aps": summarize(pred_aps, q_aps)}


def selftest():
    rng = np.random.default_rng(0)
    n = 400
    # green: calibrated strong model -- all subgroups above floor
    y = rng.integers(0, 2, n)
    p = np.column_stack([np.where(y == 0, 0.85, 0.15), np.where(y == 1, 0.85, 0.15)])
    p += rng.uniform(-0.03, 0.03, (n, 2))
    p = np.clip(p, 0, 1); p /= p.sum(1, keepdims=True)
    g = evaluate_arm(p, y, 0.1)
    assert g["thr"]["conditional_ok"] and g["aps"]["conditional_ok"], g
    # red: conditional collapse -- degrade ONLY test class_1 (break exchangeability
    # within that subgroup). Calibration stays confident -> threshold too low for
    # test class_1 -> its subgroup coverage must fall below floor.
    rng2 = np.random.default_rng(7)
    n2 = 400
    y2 = rng2.integers(0, 2, n2)
    p2 = np.column_stack([np.where(y2 == 0, 0.9, 0.1), np.where(y2 == 1, 0.9, 0.1)])
    p2 += rng2.uniform(-0.02, 0.02, (n2, 2))
    p2 = np.clip(p2, 0, 1); p2 /= p2.sum(1, keepdims=True)
    perm2 = rng2.permutation(n2)
    calib2, test2 = perm2[:n2 // 2], perm2[n2 // 2:]
    bad = test2[y2[test2] == 1]
    p2[bad] = np.column_stack([np.full(len(bad), 0.75), np.full(len(bad), 0.25)])
    r = evaluate_arm(p2, y2, 0.1, forced_split=(calib2, test2))
    collapsed = set(r["thr"]["collapsed_subgroups"]) | set(r["aps"]["collapsed_subgroups"])
    assert collapsed, ("red-team failed: no subgroup collapsed", r)
    print("SELFTEST PASS: conditional green / subgroup-collapse red")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal/conditional_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    payload = {
        "protocol": {
            "scope": "conditional coverage of round-13 conformal prediction sets",
            "subgroups": ["by true class", "by max-probability bin (0-0.7 / 0.7-0.9 / 0.9-1)"],
            "subgroup_floor": f"nominal - {SUBGROUP_TOL} (relaxed; small subgroups have high binomial SE)",
            "theory": "Vovk 2012 / Lei & Wasserman 2014: nontrivial finite-sample conditional coverage impossible distribution-free",
            "reuse": "same prob arrays and 50/50 seed=42 split as bench_conformal.py",
        },
        "arms": {},
    }

    datasets = {}
    for name, (p, yv) in build_imaging_probs().items():
        datasets[f"imaging_{name}"] = (p, yv)
    for name, (p, yv) in build_mol_probs().items():
        datasets[f"mol_{name}"] = (p, yv)

    for alpha in [0.10, 0.05]:
        payload["arms"][f"alpha_{alpha}"] = {}
        for name, (p, yv) in datasets.items():
            payload["arms"][f"alpha_{alpha}"][name] = evaluate_arm(p, yv, alpha)

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    for a, arms in payload["arms"].items():
        for name, r in arms.items():
            print(f"{a} {name:20s} marg THR={r['thr']['marginal_coverage']:.4f} APS={r['aps']['marginal_coverage']:.4f} "
                  f"collapsed THR={r['thr']['collapsed_subgroups']} APS={r['aps']['collapsed_subgroups']} "
                  f"ok={r['thr']['conditional_ok']}/{r['aps']['conditional_ok']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
