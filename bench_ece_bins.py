#!/usr/bin/env python3
"""Round 24: ECE bin-count sensitivity -- is the calibration ranking stable?

Rounds 4/13 used a fixed 15-bin ECE to claim BBBP is calibrated and EEG is not.
No round ever asked whether that ranking survives a different bin count.
This round reuses the 3 saved test-prob arrays (binary PneumoniaMNIST) and computes
ECE at 5/10/15/20/50 equal-width bins plus equal-frequency (adaptive) bins.

Verifier: ranking of the 3 models must be identical across all bin schemes;
bootstrap CI on ECE differences; a red case where ranking flips must be detected.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from medmnist import PneumoniaMNIST

ROOT = Path(__file__).resolve().parent
FILES = {
    "raddino": "data/frontier/raddino_test_prob.npy",
    "resnet18": "data/frontier/resnet18_test_prob.v2final.npy",
    "dinov2": "data/frontier/dinov2_test_prob.npy",
}
NAMES = list(FILES)


def ece_equal_width(y, p, bins):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            ece += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return float(ece)


def ece_equal_freq(y, p, bins):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    idx = np.clip(np.digitize(p, edges, right=False), 0, len(edges))
    ece = 0.0
    for b in range(len(edges) + 1):
        m = idx == b
        if m.sum():
            ece += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return float(ece)


def load():
    y = np.asarray(PneumoniaMNIST(split="test", download=False).labels).ravel().astype(int)
    p = {}
    for n in NAMES:
        a = np.load(ROOT / FILES[n])
        p[n] = a[:, 1] if a.ndim == 2 else a
    return p, y


def bootstrap_diff(y, pa, pb, bins, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(ece_equal_width(y[i], pa[i], bins) - ece_equal_width(y[i], pb[i], bins))
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def analyze(p, y):
    names = list(p)
    schemes = {f"ew{b}": {"kind": "equal_width", "bins": b} for b in [5, 10, 15, 20, 50]}
    schemes["freq10"] = {"kind": "equal_freq", "bins": 10}
    out = {}
    rankings = {}
    for sname, s in schemes.items():
        vals = {}
        for n in names:
            vals[n] = ece_equal_freq(y, p[n], s["bins"]) if s["kind"] == "equal_freq" else ece_equal_width(y, p[n], s["bins"])
        out[sname] = {"scheme": s, "ece": vals,
                      "ranking_best_to_worst": sorted(names, key=lambda n: vals[n])}
        rankings[sname] = tuple(out[sname]["ranking_best_to_worst"])
    base = rankings["ew15"]
    stable = all(r == base for r in rankings.values())
    return {
        "n_test": int(len(y)), "n_pos": int(y.sum()),
        "schemes": out,
        "ranking_at_ew15": list(base),
        "ranking_stable_across_all_schemes": bool(stable),
        "distinct_rankings": [list(r) for r in dict.fromkeys(rankings.values())],
        "bootstrap_ci_ew15": {
            f"{a}_minus_{b}": {"ci": bootstrap_diff(y, p[a], p[b], 15),
                               "point": out["ew15"]["ece"][a] - out["ew15"]["ece"][b]}
            for a, b in [(names[0], names[1]), (names[0], names[2]), (names[2], names[1])]
        },
    }


def selftest():
    rng = np.random.default_rng(5)
    n = 800
    y = rng.integers(0, 2, n)
    # two well-calibrated models + one overconfident -> ranking must be stable
    pa = np.where(y == 1, 0.8, 0.2).astype(float) + rng.normal(0, 0.01, n)
    pb = np.where(y == 1, 0.7, 0.3).astype(float) + rng.normal(0, 0.01, n)
    pc = np.where(y == 1, 0.98, 0.02).astype(float)
    r = analyze({"a": pa, "b": pb, "c": pc}, y)
    assert r["ranking_stable_across_all_schemes"], r["distinct_rankings"]
    # red case: two models whose ECE crosses between 5 and 50 bins.
    # Search over randomized probability shapes (not just gaussian noise).
    flip = False
    for seed in range(300):
        rg = np.random.default_rng(seed)
        yy = rg.integers(0, 2, 600)
        # p1: coarse bias that looks fine in 5 bins but splits badly in 50
        base = np.where(yy == 1, 0.5, 0.5).astype(float)
        coarse = rg.choice([-0.2, 0.0, 0.2], size=600)
        fine = rg.normal(0, 0.35, 600)
        p1 = np.clip(base + coarse + fine, 0.001, 0.999)
        p2 = np.where(yy == 1, 0.72, 0.28).astype(float)
        e5 = ece_equal_width(yy, p1, 5) - ece_equal_width(yy, p2, 5)
        e50 = ece_equal_width(yy, p1, 50) - ece_equal_width(yy, p2, 50)
        if e5 * e50 < 0:
            flip = True
            break
    assert flip, "could not construct a ranking-flip red case"
    print("SELFTEST PASS: stable green ranking detected / ranking-flip red case constructible")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/ece_bin_sensitivity.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    p, y = load()
    r = analyze(p, y)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(f"WROTE {out}  n={r['n_test']} pos={r['n_pos']}")
    for sname, s in r["schemes"].items():
        vals = s["ece"]
        print(f"{sname:7s} " + " ".join(f"{n}={vals[n]:.4f}" for n in NAMES) + " rank=" + ">".join(s["ranking_best_to_worst"]))
    print("stable:", r["ranking_stable_across_all_schemes"], "distinct:", r["distinct_rankings"])
    for k, v in r["bootstrap_ci_ew15"].items():
        print(k, "point", round(v["point"], 5), "CI", tuple(round(x, 5) for x in v["ci"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())