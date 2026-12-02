#!/usr/bin/env python3
"""Round 20: conformal prediction for REGRESSION -- BACE pIC50 prediction intervals.

Rounds 13-19 did conformal only for classification. This round is the first
regression conformal: split-conformal prediction intervals for continuous pIC50.

Protocol: DeepChem-style scaffold split (same code lineage as mol arms), ECFP4 +
8 RDKit descriptors, StandardScaler fit on TRAIN ONLY (round-5 lesson), two models
(Ridge + RandomForestRegressor). Calibration half of held-out test -> absolute
residual quantile q -> interval [pred-q, pred+q] on eval half.

Red team: permute eval labels -> coverage must collapse (gate can fail).
Honest boundary: constant-width intervals; conditional coverage by pIC50 band.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def desc(mol):
    return [Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol), Descriptors.TPSA(mol), Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol), Descriptors.HeavyAtomCount(mol)]


def load_bace():
    rows = []
    with open(ROOT / "data/BACE.csv") as fh:
        for r in csv.DictReader(fh):
            mol = Chem.MolFromSmiles(r["mol"])
            try:
                y = float(r["pIC50"])
            except (ValueError, TypeError):
                continue
            if mol is None:
                continue
            rows.append((Chem.MolToSmiles(mol), y, mol))
    seen = {}
    for can, y, mol in rows:
        seen.setdefault(can, (y, mol))
    items = [(can, y, mol) for can, (y, mol) in seen.items()]
    groups = {}
    for can, y, mol in items:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "NO_SC"
        groups.setdefault(sc, []).append((can, y, mol))
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    train, test = [], []
    for sc, members in order:
        (train if len(train) < 0.8 * len(items) else test).extend(members)

    def feat(batch):
        fps = np.array([GEN.GetFingerprintAsNumPy(m) for _, _, m in batch])
        ds = np.array([desc(m) for _, _, m in batch])
        return np.hstack([fps, ds])

    Xtr, ytr = feat(train), np.array([y for _, y, _ in train])
    Xte, yte = feat(test), np.array([y for _, y, _ in test])
    return Xtr, ytr, Xte, yte


def conformal_interval(model, Xc, yc, Xe, ye, alpha, scale, seed=42):
    """Split conformal regression: q = (1-alpha) quantile of |residual| on calib.

    Xc/yc = calibration pool (held-out from model fit); Xe/ye = eval pool.
    They are already disjoint -- do NOT re-split indices across the two pools.
    """
    if scale is not None:
        Xc = np.hstack([Xc[:, :2048], scale.transform(Xc[:, 2048:])])
        Xe = np.hstack([Xe[:, :2048], scale.transform(Xe[:, 2048:])])
    pred_cal = model.predict(Xc)
    resid = np.abs(yc - pred_cal)
    level = min(1.0, math.ceil((len(yc) + 1) * (1 - alpha)) / len(yc))
    q = float(np.quantile(resid, level, method="higher"))
    pred_ev = model.predict(Xe)
    covered = np.abs(ye - pred_ev) <= q
    # conditional coverage by y band (terciles of eval y)
    bands = np.digitize(ye, np.quantile(ye, [1 / 3, 2 / 3]))
    by_band = {}
    for b in range(3):
        m = bands == b
        if m.sum():
            by_band[f"band_{b}"] = {"n": int(m.sum()), "coverage": float(covered[m].mean()),
                                     "y_mean": float(ye[m].mean())}
    return {
        "alpha": alpha, "nominal": 1 - alpha, "n_calib": len(yc), "n_eval": len(ye),
        "q_abs_residual": q, "mean_interval_width": 2 * q,
        "marginal_coverage": float(covered.mean()),
        "coverage_ok": bool(covered.mean() >= 1 - alpha - 0.03),
        "mae": float(np.abs(ye - pred_ev).mean()),
        "rmse": float(np.sqrt(((ye - pred_ev) ** 2).mean())),
        "r2_eval": float(r2_score(ye, pred_ev)),
        "by_y_band": by_band,
    }


def red_team_permute(result_base, model, Xc, yc, Xe, ye, alpha, scale, seed=42):
    """Same intervals, but eval labels shuffled -> coverage must collapse."""
    if scale is not None:
        Xc = np.hstack([Xc[:, :2048], scale.transform(Xc[:, 2048:])])
        Xe = np.hstack([Xe[:, :2048], scale.transform(Xe[:, 2048:])])
    resid = np.abs(yc - model.predict(Xc))
    level = min(1.0, math.ceil((len(yc) + 1) * (1 - alpha)) / len(yc))
    q = float(np.quantile(resid, level, method="higher"))
    pred_ev = model.predict(Xe)
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(ye)
    cov = (np.abs(y_shuffled - pred_ev) <= q).mean()
    return {"label_permuted_coverage": float(cov), "q": q,
            "collapsed": bool(cov < result_base["marginal_coverage"] - 0.15)}


def selftest():
    rng = np.random.default_rng(1)
    n = 600
    X = rng.normal(size=(n, 16))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.5, n)
    model = Ridge(alpha=1.0).fit(X[:400], y[:400])
    r = conformal_interval(model, X[:400], y[:400], X[400:], y[400:], 0.1, None)
    assert r["coverage_ok"], r
    rt = red_team_permute(r, model, X[:400], y[:400], X[400:], y[400:], 0.1, None)
    assert rt["collapsed"], (r["marginal_coverage"], rt)
    print("SELFTEST PASS: regression conformal covers / label permutation collapses")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal_regression_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    Xtr, ytr, Xte, yte = load_bace()
    scale = StandardScaler().fit(Xtr[:, 2048:])  # TRAIN ONLY
    Xtr_s = np.hstack([Xtr[:, :2048], scale.transform(Xtr[:, 2048:])])
    Xte_s = np.hstack([Xte[:, :2048], scale.transform(Xte[:, 2048:])])
    # carve held-out scaffold test into disjoint calibration / eval halves
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(yte))
    calib, eval_ = perm[: len(perm) // 2], perm[len(perm) // 2:]
    Xcal, ycal = Xte_s[calib], yte[calib]
    Xev, yev = Xte_s[eval_], yte[eval_]
    payload = {
        "protocol": {
            "task": "BACE pIC50 regression (first regression conformal in this portfolio)",
            "n_unique": int(len(ytr) + len(yte)), "n_train": len(ytr), "n_test": len(yte),
            "n_calib": len(ycal), "n_eval": len(yev),
            "features": "ECFP4-2048 + 8 RDKit descriptors",
            "scaler": "StandardScaler fit on TRAIN ONLY (descriptor block)",
            "split": "DeepChem-style scaffold, zero overlap; test split 50/50 into calib/eval (seed42)",
            "method": "split conformal regression, absolute-residual quantile",
            "red_team": "permute eval labels -> coverage must collapse",
        },
        "arms": {},
    }
    for name, model in [
        ("ridge", Ridge(alpha=10.0).fit(Xtr_s, ytr)),
        ("rf", RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=4).fit(Xtr_s, ytr)),
    ]:
        payload["arms"][name] = {}
        for alpha in [0.10, 0.05]:
            res = conformal_interval(model, Xcal, ycal, Xev, yev, alpha, None)
            rt = red_team_permute(res, model, Xcal, ycal, Xev, yev, alpha, None)
            res["red_team"] = rt
            payload["arms"][name][f"alpha_{alpha}"] = res

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}  n_train={len(ytr)} n_test={len(yte)}")
    for name, arms in payload["arms"].items():
        for a, r in arms.items():
            print(f"{name:6s} {a}: cov={r['marginal_coverage']:.4f} width={r['mean_interval_width']:.3f} "
                  f"MAE={r['mae']:.3f} RMSE={r['rmse']:.3f} R2={r['r2_eval']:.3f} "
                  f"ok={r['coverage_ok']} red={r['red_team']['label_permuted_coverage']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())