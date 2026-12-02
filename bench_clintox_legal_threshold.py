#!/usr/bin/env python3
"""Round 17: legally selected decision threshold for ClinTox -- no test-set peeking.

Round 16 scanned thresholds on TEST (diagnostic only, leakage). This round selects
the positive-class decision threshold strictly from training OOF / calibration
predictions, then evaluates ONCE on the untouched scaffold test set.

Selection rules (all fit on train/calib only):
  - 'f1_calib': maximize F1 on calibration predictions
  - 'mcc_calib': maximize MCC on calibration predictions
  - 'cost_calib': minimize cost FN=5*FP (clinically asymmetric)
  - 'prevalence_calib': threshold = calibration prevalence

Then conformal coverage is reported at each LEGALLY selected threshold.
No threshold is chosen by looking at test metrics.
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_conformal import conformal_threshold  # noqa: E402
from bench_clintox_repair import load_clintox, metrics_at_threshold  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def select_threshold(y_calib, p_calib, rule):
    grid = np.linspace(0.02, 0.98, 49)
    if rule == "prevalence":
        return float(np.clip(y_calib.mean(), 0.02, 0.98))
    best, score = 0.5, -np.inf
    for thr in grid:
        m = metrics_at_threshold(p_calib, y_calib, thr)
        if rule == "f1":
            s = m["f1"]
        elif rule == "mcc":
            s = m["mcc"]
        elif rule == "cost":
            s = -(5 * m["fn"] + m["fp"]) / max(len(y_calib), 1)
        else:
            raise ValueError(rule)
        if s > score:
            best, score = float(thr), s
    return best


def conformal_with_threshold(p_pos, y, alpha, thr, seed=42):
    """Coverage of the two-class conformal set AND of the fixed legal threshold decision."""
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    calib, test = perm[: n // 2], perm[n // 2:]
    pc, yc, pt, yt = p_pos[calib], y[calib], p_pos[test], y[test]
    q = conformal_threshold(1.0 - np.where(yc == 1, pc, 1 - pc), alpha)
    pred_set = (1.0 - np.column_stack([1 - pt, pt])) <= q
    set_cov = pred_set[np.arange(len(yt)), yt].astype(bool)
    hard = (pt >= thr).astype(int)
    return {
        "n_test": int(len(yt)),
        "marginal_set_coverage": float(set_cov.mean()),
        "set_class_coverage": {f"class_{lab}": {"n": int((yt == lab).sum()),
                               "coverage": float(set_cov[yt == lab].mean())}
                               for lab in sorted(set(yt.tolist()))},
        "hard_decision": metrics_at_threshold(pt, yt, thr),
    }


def selftest():
    rng = np.random.default_rng(3)
    n = 600
    y = (rng.random(n) < 0.1).astype(int)
    X = rng.normal(size=(n, 8))
    X[y == 1] += 1.5
    clf = RandomForestClassifier(n_estimators=80, random_state=0, class_weight="balanced").fit(X, y)
    p = clf.predict_proba(X)[:, 1]
    yc, pt = y[:300], p[:300]
    for rule in ["f1", "mcc", "cost", "prevalence"]:
        thr = select_threshold(yc, pt, rule)
        assert 0.02 <= thr <= 0.98, (rule, thr)
    # legal threshold must differ from the prevalence-only rule under imbalance
    t_f1 = select_threshold(yc, pt, "f1")
    t_prev = select_threshold(yc, pt, "prevalence")
    assert abs(t_f1 - t_prev) > 1e-6, (t_f1, t_prev)
    print("SELFTEST PASS: train-only threshold rules bounded and distinct")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/clintox_legal_threshold_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    Xtr, ytr, Xte, yte = load_clintox()
    # carve train into fit / calibration (80/20), test untouched
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ytr))
    n_cal = int(0.2 * len(ytr))
    fit_idx, cal_idx = perm[n_cal:], perm[:n_cal]
    payload = {
        "protocol": {
            "goal": "legally select ClinTox positive decision threshold on train/calibration, evaluate test ONCE",
            "split": "scaffold train(1169) -> fit(935)/calibration(234); scaffold test(292) untouched",
            "model": "RF500 ECFP4-2048 class_weight='balanced' (round-16 best-AUC arm)",
            "rules": ["f1_calib", "mcc_calib", "cost_calib(FN=5*FP)", "prevalence_calib"],
            "no_test_peeking": True,
        },
        "arms": {},
    }

    clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=4,
                                 class_weight="balanced").fit(Xtr[fit_idx], ytr[fit_idx])
    p_cal = clf.predict_proba(Xtr[cal_idx])[:, 1]
    p_test = clf.predict_proba(Xte)[:, 1]
    payload["train_test_auc"] = float(roc_auc_score(yte, p_test))

    for rule in ["f1", "mcc", "cost", "prevalence"]:
        thr = select_threshold(ytr[cal_idx], p_cal, rule)
        rec = {"rule": rule, "threshold_calib_selected": thr,
               "calib_metrics": metrics_at_threshold(p_cal, ytr[cal_idx], thr),
               "test_diagnostic": conformal_with_threshold(p_test, yte, 0.10, thr),
               "test_diagnostic_95": conformal_with_threshold(p_test, yte, 0.05, thr)}
        payload["arms"][rule] = rec

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    print(f"test AUC (balanced, fit on 935 train) = {payload['train_test_auc']:.4f}")
    for rule, r in payload["arms"].items():
        t = r["test_diagnostic"]["hard_decision"]
        s = r["test_diagnostic"]["set_class_coverage"]
        print(f"{rule:12s} thr={r['threshold_calib_selected']:.3f} | calib F1={r['calib_metrics']['f1']:.3f} "
              f"MCC={r['calib_metrics']['mcc']:.3f} | TEST pred_pos={t['pred_pos']:3d} "
              f"recall={t['recall']:.3f} prec={t['precision']:.3f} mcc={t['mcc']:.3f} "
              f"| conformal c1={s['class_1']['coverage']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())