#!/usr/bin/env python3
"""Round 22: alternative scales for normalized conformal -- RF tree variance + k sweep.

Round 21: kNN(k=25) descriptor-space scale FAILED to fix conditional collapse and
lowered marginal coverage. Two untried alternatives from that round's honest boundary:
  1. RF tree-to-tree variance as epistemic-uncertainty scale (model-internal, not descriptors)
  2. sweep k in {10, 25, 50, 100} for the kNN descriptor scale

Same BACE pIC50 scaffold split, same seed42 calib/eval halves, same two models.
Gate: marginal >= 1-alpha-0.03 AND every pIC50 tercile >= 0.85 AND label-permutation red team collapses.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_conformal_regression import load_bace  # noqa: E402
from bench_conformal import conformal_threshold  # noqa: E402
from bench_conformal_normalized import build_scale, evaluate, red_team, EPS  # noqa: E402


def rf_tree_std(model, Xq):
    """Epistemic scale: std of predictions across the 500 trees, train-fitted only."""
    preds = np.array([t.predict(Xq) for t in model.estimators_])  # (500, n)
    return preds.std(axis=0) + EPS


def selftest():
    rng = np.random.default_rng(11)
    n = 900
    X = rng.normal(size=(n, 6))
    y = X[:, 0] * 2 + rng.normal(0, 0.15 + 1.8 * np.abs(X[:, 1]), n)
    tr, cal, ev = slice(0, 450), slice(450, 675), slice(675, 900)
    m = RandomForestRegressor(n_estimators=120, random_state=0).fit(X[tr], y[tr])
    s_cal = rf_tree_std(m, X[cal]); s_ev = rf_tree_std(m, X[ev])
    assert s_cal.std() > 0 and s_ev.min() > 0, (s_cal.std(), s_ev.min())
    # scale must correlate with absolute error (weak but positive is enough)
    err = np.abs(y[ev] - m.predict(X[ev]))
    assert np.corrcoef(s_ev, err)[0, 1] > 0.0, np.corrcoef(s_ev, err)[0, 1]
    print("SELFTEST PASS: RF tree-std scale is positive and tracks error")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal_scales_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    Xtr, ytr, Xte, yte = load_bace()
    sc = StandardScaler().fit(Xtr[:, 2048:])
    Dtr = sc.transform(Xtr[:, 2048:]); Dte = sc.transform(Xte[:, 2048:])
    Xtr_s = np.hstack([Xtr[:, :2048], Dtr]); Xte_s = np.hstack([Xte[:, :2048], Dte])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(yte))
    calib, eval_ = perm[: len(perm) // 2], perm[len(perm) // 2:]
    Xcal, ycal, Dcal = Xte_s[calib], yte[calib], Dte[calib]
    Xev, yev, Dev = Xte_s[eval_], yte[eval_], Dte[eval_]

    payload = {
        "protocol": {
            "task": "alternative scales for normalized conformal regression (BACE pIC50)",
            "motivation": "round-21 kNN(k=25) descriptor scale failed; try tree variance + k sweep",
            "split": "same scaffold + same seed42 calib/eval as rounds 20-21",
            "scales": ["constant", "knn_k10", "knn_k25", "knn_k50", "knn_k100", "rf_tree_std"],
            "gate": "marginal >= 1-alpha-0.03 AND all three pIC50 terciles >= 0.85 AND permutation red team collapses",
        },
        "arms": {},
    }
    for name, model in [
        ("ridge", Ridge(alpha=10.0).fit(Xtr_s, ytr)),
        ("rf", RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=4).fit(Xtr_s, ytr)),
    ]:
        resid_tr = ytr - model.predict(Xtr_s)
        p_cal, p_ev = model.predict(Xcal), model.predict(Xev)
        scales = {
            "constant": (None, None),
            "knn_k10": (build_scale(Dtr, resid_tr, Dcal, k=10), build_scale(Dtr, resid_tr, Dev, k=10)),
            "knn_k25": (build_scale(Dtr, resid_tr, Dcal, k=25), build_scale(Dtr, resid_tr, Dev, k=25)),
            "knn_k50": (build_scale(Dtr, resid_tr, Dcal, k=50), build_scale(Dtr, resid_tr, Dev, k=50)),
            "knn_k100": (build_scale(Dtr, resid_tr, Dcal, k=100), build_scale(Dtr, resid_tr, Dev, k=100)),
        }
        if name == "rf":
            scales["rf_tree_std"] = (rf_tree_std(model, Xcal), rf_tree_std(model, Xev))
        payload["arms"][name] = {}
        for alpha in [0.10, 0.05]:
            q_const = conformal_threshold(np.abs(ycal - p_cal), alpha)
            row = {}
            for sname, (s_cal, s_ev) in scales.items():
                if sname == "constant":
                    ev = evaluate(yev, p_ev, None, alpha, q_override=q_const)
                    q_used = q_const; half = np.full(len(yev), q_const)
                else:
                    q_used = conformal_threshold(np.abs(ycal - p_cal) / s_cal, alpha)
                    ev = evaluate(yev, p_ev, s_ev, alpha, q_override=q_used)
                    half = q_used * s_ev
                band_vals = [v["coverage"] for v in ev["by_band"].values()]
                rt = red_team(yev, p_ev, s_ev, alpha, ev) if s_ev is not None else red_team(yev, p_ev, None, alpha, ev)
                row[sname] = {
                    "q": float(q_used), "mean_interval_width": float(2 * half.mean()),
                    "marginal_coverage": ev["marginal_coverage"],
                    "by_band": ev["by_band"],
                    "min_band_coverage": float(min(band_vals)),
                    "marginal_ok": bool(ev["marginal_coverage"] >= 1 - alpha - 0.03),
                    "conditional_ok": bool(all(v >= 0.85 for v in band_vals)),
                    "red_team": rt,
                }
            payload["arms"][name][f"alpha_{alpha}"] = row

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    for name, arms in payload["arms"].items():
        for a, row in arms.items():
            winners = []
            for sname, r in row.items():
                flag = "PASS" if (r["marginal_ok"] and r["conditional_ok"] and r["red_team"]["collapsed"]) else "FAIL"
                print(f"{name:6s} {a} {sname:11s} cov={r['marginal_coverage']:.4f} minband={r['min_band_coverage']:.3f} "
                      f"width={r['mean_interval_width']:.3f} red={r['red_team']['permuted_coverage']:.3f} {flag}")
                if flag == "PASS":
                    winners.append(sname)
            print(f"  >>> {name} {a} WINNERS: {winners}")
    return 0


if __name__ == "__main__":
    sys.exit(main())