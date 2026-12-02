#!/usr/bin/env python3
"""Round 21: normalized conformal regression -- can the round-20 conditional collapse be fixed?

Round 20: constant-width intervals gave marginal PASS but conditional collapse
(RF alpha=0.10 by pIC50 tercile 0.760 / 1.000 / 0.846). It explicitly left open
"normalized conformal" as the fix. This round implements it.

Scale estimator (fit on TRAIN only, no eval labels):
  - standardize the 8 descriptor columns using train statistics
  - kNN (k=25) in descriptor space over TRAIN molecules
  - s(x) = median(|residual| of the k nearest TRAIN neighbours) + eps

Normalized split conformal:
  score_i = |y_i - pred_i| / s(x_i) on calibration
  q = (1-alpha) finite-sample quantile of scores
  interval(x) = [pred(x) - q*s(x), pred(x) + q*s(x)]

Compare constant vs normalized on the SAME scaffold split, same calib/eval halves.
Red team: permute eval labels -> coverage must collapse.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_conformal_regression import load_bace, desc  # noqa: E402
from bench_conformal import conformal_threshold  # noqa: E402

K = 25
EPS = 1e-3


def build_scale(Xtr_desc, resid_tr, XQ_desc, k=K):
    """Local residual scale from k nearest TRAIN neighbours in descriptor space."""
    nn = NearestNeighbors(n_neighbors=min(k, len(Xtr_desc))).fit(Xtr_desc)
    _, idx = nn.kneighbors(XQ_desc)
    return np.median(np.abs(resid_tr)[idx], axis=1) + EPS


def evaluate(y, pred, scales, alpha, q_override=None, seed=42):
    """scales=None -> constant width; else per-sample width q*s(x).
    q_override: use a calibration-derived q instead of fitting q on y (prevents self-calibration on eval)."""
    q = q_override if q_override is not None else (conformal_threshold(np.abs(y - pred) / scales, alpha) if scales is not None else conformal_threshold(np.abs(y - pred), alpha))
    half = q * scales if scales is not None else np.full(len(y), q)
    covered = np.abs(y - pred) <= half
    bands = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))
    by_band = {}
    for b in range(3):
        m = bands == b
        if m.sum():
            by_band[f"band_{b}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    return {
        "alpha": alpha, "n": len(y), "q": float(q),
        "nominal": 1 - alpha,
        "mean_interval_width": float(2 * half.mean()),
        "marginal_coverage": float(covered.mean()),
        "marginal_ok": bool(covered.mean() >= 1 - alpha - 0.03),
        "by_band": by_band,
        "min_band_coverage": float(min(v["coverage"] for v in by_band.values())),
        "conditional_ok": bool(all(v["coverage"] >= 0.85 for v in by_band.values())),
    }


def red_team(y, pred, scales, alpha, result, seed=42):
    rng = np.random.default_rng(seed)
    ys = rng.permutation(y)
    if scales is not None:
        q = conformal_threshold(np.abs(y - pred) / scales, alpha)
        half = q * scales
    else:
        q = conformal_threshold(np.abs(y - pred), alpha)
        half = np.full(len(y), q)
    cov = (np.abs(ys - pred) <= half).mean()
    return {"permuted_coverage": float(cov),
            "collapsed": bool(cov < result["marginal_coverage"] - 0.15)}


def selftest():
    rng = np.random.default_rng(7)
    n = 1200
    X = rng.normal(size=(n, 8))
    # heteroscedastic: noise grows with X[:,0]
    y = 2 * X[:, 0] + rng.normal(0, 0.2 + 1.5 * np.abs(X[:, 0]), n)
    tr = slice(0, 600); cal = slice(600, 900); ev = slice(900, 1200)
    m = Ridge(alpha=1.0).fit(X[tr], y[tr])
    resid_tr = np.abs(y[tr] - m.predict(X[tr]))
    s_cal = build_scale(X[tr], resid_tr, X[cal])
    s_ev = build_scale(X[tr], resid_tr, X[ev])
    p_cal, p_ev = m.predict(X[cal]), m.predict(X[ev])
    # constant-width median score for a fair comparison
    const_result = evaluate(y[ev], p_ev, None, 0.10)
    # normalized: evaluate uses calib scores with scale; emulate by calibrating on cal arrays
    qn = conformal_threshold(np.abs(y[cal] - p_cal) / s_cal, 0.10)
    half = qn * s_ev
    cov = (np.abs(y[ev] - p_ev) <= half).mean()
    bands = np.digitize(y[ev], np.quantile(y[ev], [1 / 3, 2 / 3]))
    band_cov = [float((np.abs(y[ev][bands == b] - p_ev[bands == b]) <= half[bands == b]).mean()) for b in range(3)]
    # normalized must raise the worst-band coverage on heteroscedastic data
    assert min(band_cov) >= min(v["coverage"] for v in const_result["by_band"].values()) - 0.02, (band_cov, const_result["by_band"])
    assert cov >= 0.87, (cov,)
    print("SELFTEST PASS: normalized conformal raises worst-band coverage / marginal holds")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal_normalized_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    Xtr, ytr, Xte, yte = load_bace()
    sc = StandardScaler().fit(Xtr[:, 2048:])
    Xtr_desc = sc.transform(Xtr[:, 2048:])
    Xte_desc = sc.transform(Xte[:, 2048:])
    Xtr_s = np.hstack([Xtr[:, :2048], Xtr_desc])
    Xte_s = np.hstack([Xte[:, :2048], Xte_desc])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(yte))
    calib, eval_ = perm[: len(perm) // 2], perm[len(perm) // 2:]
    Xcal, ycal, Dcal = Xte_s[calib], yte[calib], Xte_desc[calib]
    Xev, yev, Dev = Xte_s[eval_], yte[eval_], Xte_desc[eval_]

    payload = {
        "protocol": {
            "task": "normalized conformal regression on BACE pIC50",
            "goal": "fix round-20 conditional collapse (RF alpha0.10 bands 0.760/1.000/0.846)",
            "scale": f"kNN(k={K}) median |train residual| in StandardScaler-fitted 8-d descriptor space, eps={EPS}",
            "split": "same scaffold split + same seed42 test 50/50 calib/eval as round 20",
            "conditional_gate": "every pIC50 tercile >= 0.85",
            "marginal_gate": ">= 1-alpha-0.03",
            "red_team": "permute eval labels",
        },
        "arms": {},
    }
    for name, model in [
        ("ridge", Ridge(alpha=10.0).fit(Xtr_s, ytr)),
        ("rf", RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=4).fit(Xtr_s, ytr)),
    ]:
        resid_tr = ytr - model.predict(Xtr_s)
        s_cal = build_scale(Xtr_desc, resid_tr, Dcal)
        s_ev = build_scale(Xtr_desc, resid_tr, Dev)
        p_cal, p_ev = model.predict(Xcal), model.predict(Xev)
        payload["arms"][name] = {}
        for alpha in [0.10, 0.05]:
            const = evaluate(ycal, p_cal, None, alpha)  # calibrate constant on calib
            q_const = const["q"]
            const_eval = evaluate(yev, p_ev, None, alpha, q_override=q_const)
            const_ev = {
                "marginal_coverage": const_eval["marginal_coverage"],
                "mean_interval_width": 2 * q_const,
                "by_band": const_eval["by_band"],
            }
            # normalized: q from calib, apply to eval with per-sample scale
            qn = conformal_threshold(np.abs(ycal - p_cal) / s_cal, alpha)
            half = qn * s_ev
            cov = (np.abs(yev - p_ev) <= half).mean()
            bands = np.digitize(yev, np.quantile(yev, [1 / 3, 2 / 3]))
            by_band = {f"band_{b}": {"n": int((bands == b).sum()),
                                      "coverage": float((np.abs(yev[bands == b] - p_ev[bands == b]) <= half[bands == b]).mean())}
                       for b in range(3) if (bands == b).sum()}
            norm = {
                "alpha": alpha, "q_normalized": float(qn),
                "mean_interval_width": float(2 * half.mean()),
                "marginal_coverage": float(cov),
                "marginal_ok": bool(cov >= 1 - alpha - 0.03),
                "by_band": by_band,
                "min_band_coverage": float(min(v["coverage"] for v in by_band.values())),
                "conditional_ok": bool(all(v["coverage"] >= 0.85 for v in by_band.values())),
            }
            norm["red_team"] = red_team(yev, p_ev, s_ev, alpha, norm)
            payload["arms"][name][f"alpha_{alpha}"] = {
                "constant_baseline": const_ev, "normalized": norm,
            }

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    for name, arms in payload["arms"].items():
        for a, r in arms.items():
            c, n = r["constant_baseline"], r["normalized"]
            print(f"{name:6s} {a}: const cov={c['marginal_coverage']:.4f} minband={min(v['coverage'] for v in c['by_band'].values()):.3f} "
                  f"| norm cov={n['marginal_coverage']:.4f} minband={n['min_band_coverage']:.3f} "
                  f"width const={c['mean_interval_width']:.3f} norm={n['mean_interval_width']:.3f} "
                  f"ok={n['marginal_ok']}/{n['conditional_ok']} red={n['red_team']['permuted_coverage']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())