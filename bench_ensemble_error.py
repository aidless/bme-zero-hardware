#!/usr/bin/env python3
"""Round 19: error decomposition + ensemble gain across 3 frozen backbones.

Round 7-8 reported paired AUC/McNemar for Rad-DINO / dinov2 / ResNet18 on
PneumoniaMNIST, but never asked whether their ERRORS are complementary and
whether a simple ensemble beats the best single model.

Pure CPU / numpy: reuses the 3 saved test-prob .npy files. No GPU, no retraining.

Decisions:
  - error decomposition: how often all-3 correct / all-3 wrong / exactly 2 / exactly 1
  - ensemble: majority vote + mean probability, acc/AUC vs best single
  - paired McNemar ensemble vs best single (exact binomial via scipy)
  - bootstrap CI on accuracy and AUC (2000 resamples, seed 42)
  - oracle upper bound: fraction where >=1 model correct (ceiling of any vote)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from medmnist import PneumoniaMNIST
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
NAMES = ["raddino", "resnet18", "dinov2"]
FILES = {
    "raddino": "data/frontier/raddino_test_prob.npy",
    "resnet18": "data/frontier/resnet18_test_prob.v2final.npy",
    "dinov2": "data/frontier/dinov2_test_prob.npy",
}


def load():
    y = np.asarray(PneumoniaMNIST(split="test", download=False).labels).ravel().astype(int)
    probs = {}
    for n in NAMES:
        p = np.load(ROOT / FILES[n])
        if p.ndim == 2:
            p = p[:, 1]
        assert p.shape == (len(y),), (n, p.shape)
        probs[n] = p
    return probs, y


def boot_ci(metric_fn, y, score, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(metric_fn(y[idx], score[idx]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def analyze(probs, y):
    names = list(probs.keys())
    correct = np.column_stack([(probs[n] >= 0.5).astype(int) == y for n in names])
    n_correct = correct.sum(1)
    decomp = {f"{int(k)}_correct": int((n_correct == k).sum()) for k in range(4)}
    decomp["all_correct"] = decomp["3_correct"]
    decomp["all_wrong"] = decomp["0_correct"]

    # per-model acc/AUC with paired bootstrap CI
    singles = {}
    for n in names:
        pred = (probs[n] >= 0.5).astype(int)
        acc = float((pred == y).mean())
        auc = float(roc_auc_score(y, probs[n]))
        singles[n] = {
            "acc": acc,
            "acc_ci": boot_ci(lambda yy, ss: ((ss >= 0.5).astype(int) == yy).mean(), y, probs[n]),
            "auc": auc,
            "auc_ci": boot_ci(lambda yy, ss: roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else 0.5, y, probs[n]),
        }

    # ensemble: majority vote (sum of 3 binary) and mean probability
    vote = (np.column_stack([probs[n] >= 0.5 for n in names]).sum(1) >= 2).astype(int)
    mean_prob = np.mean([probs[n] for n in names], axis=0)
    ens_acc = float((vote == y).mean())
    ens_auc = float(roc_auc_score(y, mean_prob))
    ensemble = {
        "majority_vote": {
            "acc": ens_acc,
            "acc_ci": boot_ci(lambda yy, ss: ((ss >= 0.5).astype(int) == yy).mean(), y, vote),
        },
        "mean_prob": {
            "auc": ens_auc,
            "auc_ci": boot_ci(lambda yy, ss: roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else 0.5, y, mean_prob),
        },
    }

    # best single by accuracy; McNemar exact binomial on discordant pairs
    best = max(names, key=lambda n: singles[n]["acc"])
    bp = (probs[best] >= 0.5).astype(int)
    b01 = int(((bp == 1) & (vote == 0)).sum())   # best right, ensemble wrong
    b10 = int(((bp == 0) & (vote == 1)).sum())   # best wrong, ensemble right
    mcn = binomtest(b10, b10 + b01, 0.5, alternative="two-sided") if b10 + b01 else None

    return {
        "n_test": int(len(y)), "n_pos": int(y.sum()),
        "error_decomposition": decomp,
        "oracle_ceiling_ge1_correct": float((n_correct >= 1).mean()),
        "singles": singles,
        "ensemble": ensemble,
        "ensemble_vs_best": {
            "best_single_by_acc": best,
            "best_acc": singles[best]["acc"],
            "ensemble_acc": ens_acc,
            "delta_acc": ens_acc - singles[best]["acc"],
            "discordant_best_right_ens_wrong": b01,
            "discordant_best_wrong_ens_right": b10,
            "mcnemar_p": float(mcn.pvalue) if mcn else None,
        },
    }


def selftest():
    rng = np.random.default_rng(0)
    n, y = 200, np.zeros(200, dtype=int)
    y[:100] = 1
    # 3 identical models -> no partial disagreement (0/1/2 correct all zero)
    p = np.clip(0.5 + 0.4 * (2 * y - 1) + rng.normal(0, 0.01, n), 0, 1)
    r = analyze({"a": p, "b": p.copy(), "c": p.copy()}, y)
    assert r["error_decomposition"]["1_correct"] == 0 and r["error_decomposition"]["2_correct"] == 0, r["error_decomposition"]
    # complementary models -> oracle ceiling should be 1.0
    p2a = np.where(y == 1, 0.9, 0.1)
    p2b = np.where(y == 0, 0.9, 0.1)
    r2 = analyze({"a": p2a, "b": p2b, "c": np.full(n, 0.5)}, y)
    assert r2["oracle_ceiling_ge1_correct"] == 1.0, r2["oracle_ceiling_ge1_correct"]
    print("SELFTEST PASS: identical models no complementarity / complementary models oracle=1.0")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/ensemble_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    probs, y = load()
    r = analyze(probs, y)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    print("error decomposition:", r["error_decomposition"], "oracle", round(r["oracle_ceiling_ge1_correct"], 4))
    for n in NAMES:
        s = r["singles"][n]
        print(f"{n:10s} acc={s['acc']:.4f} {s['acc_ci']} auc={s['auc']:.4f} {s['auc_ci']}")
    print("ensemble vote acc", r["ensemble"]["majority_vote"], "mean auc", r["ensemble"]["mean_prob"])
    print("vs best:", r["ensemble_vs_best"])
    return 0


if __name__ == "__main__":
    sys.exit(main())