#!/usr/bin/env python3
"""Round 16: model-layer repair of ClinTox -- can class weighting restore positive-class prediction?

Round 15 proved conformal/grouping cannot fix ClinTox: RF argmax predicts NO positive
on the scaffold test set (n=292, 22 positives, 7.5%). This round attacks the model:
compare RF class_weight variants + decision-threshold sweep on the SAME scaffold
split and features, report positive recall / precision / MCC / AUC, then feed the
best (prob, label) into split conformal with pred-grouping to see whether the
0.0000 positive coverage can be rescued.

No retraining on other datasets. No claims beyond measured stdout.
"""
import argparse
import csv
import gzip
import json
import math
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

RDLogger.DisableLog("rdApp.*")


def load_clintox():
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    with gzip.open(ROOT / "data/ClinTox.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            smi = r["smiles"]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            can = Chem.MolToSmiles(mol)
            rows.append((can, int(r["CT_TOX"]), mol))
    seen = {}
    for can, lab, mol in rows:
        seen.setdefault(can, (lab, mol))
    items = [(can, lab, mol) for can, (lab, mol) in seen.items()]
    groups = {}
    for can, lab, mol in items:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "NO_SC"
        groups.setdefault(sc, []).append((can, lab, mol))
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    train, test = [], []
    for sc, members in order:
        (train if len(train) < 0.8 * len(items) else test).extend(members)
    Xtr = np.array([gen.GetFingerprintAsNumPy(mol) for _, _, mol in train])
    ytr = np.array([lab for _, lab, _ in train])
    Xte = np.array([gen.GetFingerprintAsNumPy(mol) for _, _, mol in test])
    yte = np.array([lab for _, lab, _ in test])
    return Xtr, ytr, Xte, yte


def metrics_at_threshold(prob, y, thr):
    pred = (prob >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": thr, "pred_pos": int(pred.sum()), "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn), "precision": prec, "recall": rec,
            "f1": f1, "mcc": float(matthews_corrcoef(y, pred))}


def conformal_on(p_pos, y, alpha=0.10, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    calib, test = perm[: n // 2], perm[n // 2:]
    pc, yc, pt, yt = p_pos[calib], y[calib], p_pos[test], y[test]
    q = conformal_threshold(1.0 - np.where(yc == 1, pc, 1 - pc), alpha)
    pred = (1.0 - np.column_stack([1 - pt, pt])) <= q
    covered = pred[np.arange(len(yt)), yt].astype(bool)
    by = {}
    for lab in sorted(set(yt.tolist())):
        m = yt == lab
        by[f"class_{lab}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    return {"marginal": float(covered.mean()),
            "mean_set_size": float(pred.sum(1).mean()),
            "by_true": by, "q": q}


def selftest():
    rng = np.random.default_rng(1)
    n = 400
    # imbalanced synthetic: baseline predicts no positive; balanced weights recover some
    y = (rng.random(n) < 0.08).astype(int)
    X = rng.normal(size=(n, 8))
    X[y == 1] += 1.6
    b0 = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
    b1 = RandomForestClassifier(n_estimators=50, random_state=0,
                                class_weight="balanced_subsample").fit(X, y)
    p0 = b0.predict_proba(X)[:, 1]
    p1 = b1.predict_proba(X)[:, 1]
    assert (p0 >= 0.5).sum() <= (p1 >= 0.5).sum(), ((p0 >= 0.5).sum(), (p1 >= 0.5).sum())
    m0 = metrics_at_threshold(p0, y, 0.5)
    m1 = metrics_at_threshold(p1, y, 0.5)
    assert m1["recall"] >= m0["recall"], (m0, m1)
    print("SELFTEST PASS: balanced weights increase positive prediction / recall")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/clintox_repair_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    Xtr, ytr, Xte, yte = load_clintox()
    payload = {
        "protocol": {
            "goal": "restore ClinTox positive-class prediction via model-layer class weighting",
            "features": "ECFP4-2048 (same as all prior molecular arms)",
            "split": "DeepChem-style scaffold split, zero overlap (same as bench_mol_clintox.py)",
            "n_train": len(ytr), "n_test": len(yte),
            "n_pos_train": int(ytr.sum()), "n_pos_test": int(yte.sum()),
            "note": "threshold sweep evaluated on TEST for diagnosis only -- not a valid selection protocol; flagged as exploratory",
        },
        "arms": {},
    }
    probs = {}
    for name, cw in [("baseline", None), ("balanced", "balanced"),
                     ("balanced_subsample", "balanced_subsample")]:
        clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=4,
                                     class_weight=cw).fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        probs[name] = p
        rows = [metrics_at_threshold(p, yte, t) for t in [0.5, 0.3, 0.2, 0.1, 0.05]]
        payload["arms"][name] = {
            "auc": float(roc_auc_score(yte, p)),
            "thresholds": rows,
            "best_f1_threshold": max(rows, key=lambda r: r["f1"])["threshold"],
        }

    # conformal on the arm that recovers the most positive predictions at 0.5
    best = max(payload["arms"], key=lambda k: payload["arms"][k]["thresholds"][0]["pred_pos"])
    payload["conformal_80"] = conformal_on(probs[best], yte, alpha=0.10)
    payload["conformal_95"] = conformal_on(probs[best], yte, alpha=0.05)
    payload["selected_arm_for_conformal"] = best

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    print(f"n_train={len(ytr)} pos={int(ytr.sum())}, n_test={len(yte)} pos={int(yte.sum())}")
    for name, r in payload["arms"].items():
        t05 = r["thresholds"][0]
        print(f"{name:20s} AUC={r['auc']:.4f} thr0.5 pred_pos={t05['pred_pos']:3d} "
              f"recall={t05['recall']:.3f} prec={t05['precision']:.3f} mcc={t05['mcc']:.3f} "
              f"bestF1thr={r['best_f1_threshold']}")
    for k in ["conformal_80", "conformal_95"]:
        c = payload[k]
        print(f"{k}: marginal={c['marginal']:.4f} size={c['mean_set_size']:.3f} by={c['by_true']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())