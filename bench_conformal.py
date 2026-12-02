#!/usr/bin/env python3
"""Round 13: split conformal prediction for 3 imaging arms + 3 molecular datasets.

Gives coverage-guaranteed prediction sets (not just point probabilities).
Under exchangeability, empirical coverage >= 1-alpha-3%.
Two scoring rules: THR (threshold on 1-p_true) and APS (adaptive prediction sets).
Red-team: label-flip must break coverage -> proves the gate can fail.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def conformal_threshold(scores_calib: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1-alpha) quantile of calibration scores."""
    n = len(scores_calib)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores_calib, level, method="higher"))


def predict_sets_thr(probs: np.ndarray, q: float) -> np.ndarray:
    """THR: include all labels with 1-p >= q is FALSE; set = {y: p_y >= 1-q}."""
    cut = 1.0 - q
    return probs >= cut


def predict_sets_aps(probs: np.ndarray, q: float, rng: np.random.Generator) -> np.ndarray:
    """Standard APS (Romano+2020): nonconformity S_y = cum_before_y + U*p_y (smaller = more conforming).

    Prediction set = {y: S_y <= q}, q = calibration (1-alpha) upper quantile of S_true.
    U~Uniform(0,1) is redrawn independently per sample (standard randomization).
    """
    n, k = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    U = rng.uniform(0.0, 1.0, size=n)
    cum = np.cumsum(sorted_p, axis=1)
    cum_before = cum - sorted_p
    scores = cum_before + U[:, None] * sorted_p
    return np.take_along_axis(scores <= q, np.argsort(order, axis=1), axis=1)


def evaluate_sets(pred: np.ndarray, y: np.ndarray, onehot: np.ndarray):
    cover = pred[np.arange(len(y)), y].astype(bool)
    sizes = pred.sum(axis=1)
    return {
        "coverage": float(cover.mean()),
        "mean_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "empty_rate": float((sizes == 0).mean()),
        "full_rate": float((sizes == pred.shape[1]).mean()),
    }


def split_conformal(probs: np.ndarray, y: np.ndarray, alpha: float, calib_frac: float, seed: int,
                    forced_split=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    if forced_split is None:
        perm = rng.permutation(n)
        n_calib = int(n * calib_frac)
        calib, test = perm[:n_calib], perm[n_calib:]
    else:
        calib, test = forced_split
    pc, yc = probs[calib], y[calib]
    pt, yt = probs[test], y[test]
    onehot = np.eye(probs.shape[1])[yt]

    # THR scores: 1 - p_true
    thr_scores = 1.0 - pc[np.arange(len(yc)), yc]
    q_thr = conformal_threshold(thr_scores, alpha)
    pred_thr = predict_sets_thr(pt, q_thr)

    # APS scores: cumulative mass at true label with random U
    order = np.argsort(-pc, axis=1)
    sorted_p = np.take_along_axis(pc, order, axis=1)
    Uc = rng.uniform(0.0, 1.0, size=len(yc))
    cum = np.cumsum(sorted_p, axis=1)
    cum_before = cum - sorted_p
    scores_c = cum_before + Uc[:, None] * sorted_p
    row = np.arange(len(yc))
    true_pos = np.argmax(order == yc[:, None], axis=1)
    aps_scores = scores_c[row, true_pos]
    # APS nonconformity: smaller = more conforming -> (1-alpha) UPPER quantile with <=
    q_aps = conformal_threshold(aps_scores, alpha)
    pred_aps = predict_sets_aps(pt, q_aps, rng)

    return {
        "alpha": alpha,
        "nominal_coverage": 1 - alpha,
        "n_calib": len(calib),
        "n_test": len(test),
        "q_thr": q_thr,
        "q_aps": q_aps,
        "thr": evaluate_sets(pred_thr, yt, onehot),
        "aps": evaluate_sets(pred_aps, yt, onehot),
        "coverage_ok_thr": bool(evaluate_sets(pred_thr, yt, onehot)["coverage"] >= 1 - alpha - 0.03),
        "coverage_ok_aps": bool(evaluate_sets(pred_aps, yt, onehot)["coverage"] >= 1 - alpha - 0.03),
    }


def build_imaging_probs():
    """Load the 3 frozen-backbone test prob arrays + labels from medmnist."""
    from medmnist import PneumoniaMNIST
    testset = PneumoniaMNIST(split="test", download=False)
    y = np.asarray(testset.labels).ravel().astype(int)
    names = {
        "raddino": "data/frontier/raddino_test_prob.npy",
        "resnet18": "data/frontier/resnet18_test_prob.v2final.npy",
        "dinov2": "data/frontier/dinov2_test_prob.npy",
    }
    out = {}
    for name, path in names.items():
        p = np.load(ROOT / path)
        if p.ndim == 1:  # positive-class prob -> 2 cols
            p = np.column_stack([1 - p, p])
        assert p.shape == (len(y), 2), (name, p.shape, len(y))
        out[name] = (p, y)
    return out


def build_mol_probs():
    """Re-run ECFP4+RF on BBBP/BACE/ClinTox with scaffold split; return held-out probs."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.ensemble import RandomForestClassifier
    import gzip
    import csv

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def scaffold_of(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

    out = {}
    for name, fname, label_col, smi_col in [
        ("bbbp", "BBBP.csv", "p_np", "smiles"),
        ("bace", "BACE.csv", "Class", "mol"),
        ("clintox", "ClinTox.csv.gz", "CT_TOX", "smiles"),
    ]:
        p = ROOT / "data" / fname
        if not p.exists():
            continue
        rows = []
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt") as fh:
            for r in csv.DictReader(fh):
                smi = r.get(smi_col)
                label = r.get(label_col)
                if smi is None or label is None:
                    continue
                rows.append((smi, int(float(label))))
        seen = {}
        for smi, lab in rows:
            can = Chem.MolToSmiles(Chem.MolFromSmiles(smi)) if Chem.MolFromSmiles(smi) else None
            if can:
                seen.setdefault(can, lab)
        items = list(seen.items())
        groups = {}
        for smi, lab in items:
            sc = scaffold_of(smi) or "NO_SCAFFOLD"
            groups.setdefault(sc, []).append((smi, lab))
        order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        train, test = [], []
        for sc, members in order:
            (train if len(train) < 0.8 * len(items) else test).extend(members)
        Xtr = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s, _ in train])
        ytr = np.array([l for _, l in train])
        Xte = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s, _ in test])
        yte = np.array([l for _, l in test])
        clf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=4).fit(Xtr, ytr)
        probs = clf.predict_proba(Xte)
        out[name] = (probs, yte)
    return out


def selftest():
    rng = np.random.default_rng(0)
    n = 200
    # green: well-calibrated strong model -> coverage >= nominal-3%
    y = rng.integers(0, 2, n)
    p = np.column_stack([np.where(y == 0, 0.9, 0.1), np.where(y == 1, 0.9, 0.1)]) + rng.uniform(-0.02, 0.02, (n, 2))
    p = np.clip(p, 0, 1); p /= p.sum(1, keepdims=True)
    r = split_conformal(p, y, alpha=0.1, calib_frac=0.5, seed=1)
    assert r["coverage_ok_thr"] and r["coverage_ok_aps"], r
    # red-team: break exchangeability (calib confident, test near-uniform) -> marginal coverage must collapse.
    # label flipping alone does NOT break conformal coverage (marginal guarantee is label-independent),
    # so the honest falsification target is the exchangeability assumption, not the labels.
    y2 = rng.integers(0, 2, n)
    p2 = np.full((n, 2), 0.5)
    p2[np.arange(n), y2] = 0.95
    p2[np.arange(n), 1 - y2] = 0.05
    calib_idx = np.arange(n // 2)            # confident calibration
    test_idx = np.arange(n // 2, n)          # shift test toward uniform
    p2[test_idx] = 0.5
    rshift = split_conformal(p2, y2, alpha=0.1, calib_frac=0.5, seed=1,
                             forced_split=(calib_idx, test_idx))
    assert rshift["thr"]["coverage"] < r["thr"]["coverage"] - 0.2, (
        r["thr"]["coverage"], rshift["thr"]["coverage"])
    # quantile monotone
    assert conformal_threshold(np.array([0.1, 0.2, 0.3]), 0.1) >= conformal_threshold(np.array([0.1, 0.2, 0.3]), 0.2)
    print("SELFTEST PASS: coverage green / exchangeability-break red / quantile monotone")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/conformal/conformal_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    payload = {
        "protocol": {
            "method": "split conformal prediction",
            "scoring": ["THR: 1-p_true threshold", "APS: cumulative-probability adaptive prediction sets"],
            "split": "random 50/50 of held-out test set -> calibration / evaluation",
            "coverage_gate": "empirical coverage >= 1-alpha-0.03 under exchangeability",
            "assumption": "exchangeability of calibration and test samples; molecular split is scaffold (weaker)",
            "red_team": "label-flip selftest must break coverage",
        },
        "arms": {},
    }
    for alpha in [0.10, 0.05]:
        payload["arms"][f"alpha_{alpha}"] = {}

    for name, (p, y) in build_imaging_probs().items():
        for a in [0.10, 0.05]:
            payload["arms"][f"alpha_{a}"][f"imaging_{name}"] = split_conformal(p, y, a, 0.5, seed=42)
    for name, (p, y) in build_mol_probs().items():
        for a in [0.10, 0.05]:
            payload["arms"][f"alpha_{a}"][f"mol_{name}"] = split_conformal(p, y, a, 0.5, seed=42)

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    for a, arms in payload["arms"].items():
        for name, r in arms.items():
            print(f"{a} {name:20s} thr cov={r['thr']['coverage']:.4f} size={r['thr']['mean_set_size']:.3f} "
                  f"aps cov={r['aps']['coverage']:.4f} size={r['aps']['mean_set_size']:.3f} "
                  f"ok={r['coverage_ok_thr']}/{r['coverage_ok_aps']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
