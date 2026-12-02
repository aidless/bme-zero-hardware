#!/usr/bin/env python3
"""Round 15: group-conditional (Mondrian) conformal -- can subgroup collapse be fixed?

Round 14 found marginal coverage 12/12 PASS but conditional coverage 4/6 FAIL.
This round tests the standard fix: Mondrian conformal -- compute a SEPARATE
quantile per group instead of one global threshold.

Two group definitions:
  - 'pred': by argmax(probs) -- legal at test time (no true label needed).
  - 'true': by true label -- ORACLE upper bound only (unavailable at test time),
            quantifies the ceiling if groups were known.

Honest finding path: if the model never predicts a class, 'pred' grouping cannot
cover it; report that as a model defect, not a conformal failure.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_conformal import (  # noqa: E402
    conformal_threshold, build_imaging_probs, build_mol_probs,
)


def mondrian(probs, y, alpha, seed=42, group_by="pred", min_group=10, forced_split=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    if forced_split is None:
        perm = rng.permutation(n)
        calib, test = perm[: n // 2], perm[n // 2:]
    else:
        calib, test = forced_split
    pc, yc, gc = probs[calib], y[calib], None
    pt, yt = probs[test], y[test]
    grp_c = probs[calib].argmax(1) if group_by == "pred" else yc
    grp_t = probs[test].argmax(1) if group_by == "pred" else yt

    # THR nonconformity: 1 - p_true
    score_c = 1.0 - pc[np.arange(len(yc)), yc]
    global_q = conformal_threshold(score_c, alpha)

    groups = sorted(set(grp_c.tolist()))
    q_map, fallbacks = {}, {}
    for g in groups:
        m = grp_c == g
        if m.sum() >= min_group:
            q_map[g] = conformal_threshold(score_c[m], alpha)
        else:
            q_map[g] = global_q
            fallbacks[str(g)] = int(m.sum())

    # test prediction sets
    pred = np.zeros((len(yt), probs.shape[1]), dtype=bool)
    for i in range(len(yt)):
        q = q_map.get(int(grp_t[i]), global_q)
        pred[i] = (1.0 - pt[i]) <= q

    covered = pred[np.arange(len(yt)), yt].astype(bool)
    by_true = {}
    for lab in sorted(set(yt.tolist())):
        m = yt == lab
        by_true[f"class_{lab}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    by_pred = {}
    for lab in sorted(set(grp_t.tolist())):
        m = grp_t == lab
        by_pred[f"pred_{lab}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}

    nominal = 1 - alpha
    floor = nominal - 0.10
    fails = [k for k, v in {**by_true, **by_pred}.items()
             if v["n"] >= 10 and v["coverage"] < floor]
    return {
        "group_by": group_by, "alpha": alpha, "nominal": nominal, "floor": floor,
        "marginal_coverage": float(covered.mean()),
        "mean_set_size": float(pred.sum(1).mean()),
        "empty_rate": float((pred.sum(1) == 0).mean()),
        "q_map": q_map, "global_q": global_q,
        "fallback_groups": fallbacks,
        "by_true_label": by_true, "by_pred_group": by_pred,
        "collapsed": fails, "conditional_ok": len(fails) == 0,
    }


def global_baseline(probs, y, alpha, seed=42, forced_split=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    if forced_split is None:
        perm = rng.permutation(n)
        calib, test = perm[: n // 2], perm[n // 2:]
    else:
        calib, test = forced_split
    pc, yc, pt, yt = probs[calib], y[calib], probs[test], y[test]
    q = conformal_threshold(1.0 - pc[np.arange(len(yc)), yc], alpha)
    pred = (1.0 - pt) <= q
    covered = pred[np.arange(len(yt)), yt].astype(bool)
    by_true = {}
    for lab in sorted(set(yt.tolist())):
        m = yt == lab
        by_true[f"class_{lab}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    floor = 1 - alpha - 0.10
    fails = [k for k, v in by_true.items() if v["n"] >= 10 and v["coverage"] < floor]
    return {"marginal_coverage": float(covered.mean()),
            "by_true_label": by_true, "collapsed": fails, "conditional_ok": len(fails) == 0}


def selftest():
    rng = np.random.default_rng(0)
    n = 800
    # two groups with very different difficulty; global threshold will starve group 1
    # rare hard class (15%) at conf 0.55; easy class (85%) at conf 0.9.
    # Global 90%-quantile score = 0.1 (driven by easy majority) -> hard class starved.
    y = (rng.random(n) < 0.06).astype(int)
    p = np.zeros((n, 2))
    for i in range(n):
        conf = 0.9 if y[i] == 0 else 0.55
        p[i, y[i]] = conf
        p[i, 1 - y[i]] = 1 - conf
    p = np.clip(p, 1e-4, 1 - 1e-4)
    p /= p.sum(1, keepdims=True)
    forced = (np.arange(0, n // 2), np.arange(n // 2, n))
    g = mondrian(p, y, 0.1, group_by="true", forced_split=forced)
    gb = global_baseline(p, y, 0.1, forced_split=forced)
    # Mondrian must rescue the hard group relative to global
    hard = g["by_true_label"]["class_1"]["coverage"]
    hard_glob = gb["by_true_label"]["class_1"]["coverage"]
    assert hard > hard_glob + 0.05, (hard, hard_glob)
    assert g["conditional_ok"], g
    # red: pred-grouping on a model that never predicts class 1 cannot cover it
    p2 = p.copy()
    p2[:, 1] = 0.0; p2[:, 0] = 1.0
    r = mondrian(p2, y, 0.1, group_by="pred", forced_split=forced)
    assert r["by_true_label"]["class_1"]["coverage"] < 0.5, r
    print("SELFTEST PASS: mondrian rescues hard group / pred-grouping cannot fix dead model")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal/grouped_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    payload = {
        "protocol": {
            "scope": "group-conditional (Mondrian) conformal vs global baseline",
            "groups": "pred = argmax(probs), legal at test time; true = true label, oracle ceiling only",
            "min_group": 10,
            "subgroup_floor": "nominal - 0.10",
            "seed": 42,
        },
        "arms": {},
    }
    datasets = {}
    for name, (p, y) in build_imaging_probs().items():
        datasets[f"imaging_{name}"] = (p, y)
    for name, (p, y) in build_mol_probs().items():
        datasets[f"mol_{name}"] = (p, y)

    for alpha in [0.10, 0.05]:
        payload["arms"][f"alpha_{alpha}"] = {}
        for name, (p, y) in datasets.items():
            payload["arms"][f"alpha_{alpha}"][name] = {
                "global": global_baseline(p, y, alpha),
                "mondrian_pred": mondrian(p, y, alpha, group_by="pred"),
                "mondrian_true_oracle": mondrian(p, y, alpha, group_by="true"),
            }

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    for a, arms in payload["arms"].items():
        for name, r in arms.items():
            c0g = r["mondrian_pred"]["by_true_label"].get("class_0", {}).get("coverage")
            c1g = r["mondrian_pred"]["by_true_label"].get("class_1", {}).get("coverage")
            print(f"{a} {name:20s} global marg={r['global']['marginal_coverage']:.4f} fail={r['global']['collapsed']} "
                  f"| pred-group c0={c0g} c1={c1g} fail={r['mondrian_pred']['collapsed']} "
                  f"| oracle c0={r['mondrian_true_oracle']['by_true_label'].get('class_0',{}).get('coverage')} "
                  f"c1={r['mondrian_true_oracle']['by_true_label'].get('class_1',{}).get('coverage')} "
                  f"fail={r['mondrian_true_oracle']['collapsed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())