#!/usr/bin/env python3
"""Round 25: cross-domain ECE bin sensitivity -- BBBP vs EEG (round-4 claims).

Round 4 claimed BBBP is well-calibrated (ECE 0.0409) and EEG poorly (0.1521)
using a single 15-bin ECE. This round regenerates OOF probabilities for both and
checks whether that ranking survives 6 bin schemes.

IMPORTANT caliber note: BBBP here uses full-fit 5-fold OOF (as round 4 did),
NOT the scaffold split used by the rigorous molecular arms. Do not conflate.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bench_ece_bins import ece_equal_width, ece_equal_freq  # noqa: E402

SEED = 42
SCHEMES = {f"ew{b}": ("w", b) for b in [5, 10, 15, 20, 50]}
SCHEMES["freq10"] = ("f", 10)


def ece(y, p, scheme):
    kind, b = scheme
    return ece_equal_freq(y, p, b) if kind == "f" else ece_equal_width(y, p, b)


def bbbp_oof():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    rows = list(csv.DictReader(open(ROOT / "data/BBBP.csv", encoding="utf-8")))
    X, y = [], []
    for r in rows:
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        X.append(np.asarray(fp, dtype=np.float32)); y.append(int(r["p_np"]))
    X, y = np.asarray(X), np.asarray(y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return p, y


def eeg_oof():
    """Reuse the 9-subject subject-specific OOF probabilities from round 5 (already on disk)."""
    d = json.load(open(ROOT / "data/eeg/eeg_extended_metrics.json", encoding="utf-8"))
    probs, labels = [], []
    for arm in ["csp_lr", "tangent_lr"]:
        pp, yy = [], []
        for subj in range(1, 10):
            rec = d["predictions"]["subject_specific"][arm][str(subj)]
            pp.extend(rec["prob"]); yy.extend(int(v) - 1 for v in rec["y"])  # {1,2} -> {0,1}
        probs.append(np.asarray(pp, dtype=float)); labels.append(np.asarray(yy, dtype=int))
    return probs, labels



def analyze(probs, labels):
    names = list(probs)
    out = {}
    ranks = {}
    for sname, s in SCHEMES.items():
        vals = {n: ece(labels[n], probs[n], s) for n in names}
        out[sname] = {"scheme": list(s), "ece": {n: round(v, 6) for n, v in vals.items()},
                      "ranking_best_to_worst": sorted(names, key=lambda n: vals[n])}
        ranks[sname] = tuple(out[sname]["ranking_best_to_worst"])
    base = ranks["ew15"]
    return {"n": {n: int(len(labels[n])) for n in names},
            "schemes": out, "ranking_at_ew15": list(base),
            "ranking_stable": all(r == base for r in ranks.values()),
            "distinct_rankings": [list(r) for r in dict.fromkeys(ranks.values())]}


def selftest():
    rng = np.random.default_rng(11)
    n = 600
    ya = rng.integers(0, 2, n); yb = rng.integers(0, 2, n)
    pa = np.where(ya == 1, 0.85, 0.15).astype(float) + rng.normal(0, 0.01, n)
    pb = np.where(yb == 1, 0.60, 0.40).astype(float) + rng.normal(0, 0.01, n)
    r = analyze({"bbbp": pa, "eeg": pb}, {"bbbp": ya, "eeg": yb})
    assert r["ranking_stable"] and r["ranking_at_ew15"][0] == "bbbp", r
    # red: reverse the probability assignments -> ew15 first must change.
    # Must re-pair with the labels that generated each probability distribution.
    r2 = analyze({"bbbp": pb, "eeg": pa}, {"bbbp": yb, "eeg": ya})
    assert r2["ranking_at_ew15"][0] == "eeg", r2
    print("SELFTEST PASS: stable green ranking / reversed ranking detected as red")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", default="data/ece_crossdomain.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    probs, labels = {}, {}
    pb, yb = bbbp_oof(); probs["bbbp"], labels["bbbp"] = pb, yb
    eeg_probs, eeg_labels = eeg_oof()
    for arm, (pe, ye) in zip(["eeg_csp", "eeg_tangent"], zip(eeg_probs, eeg_labels)):
        probs[arm], labels[arm] = pe, ye
    r = analyze(probs, labels)
    r["caliber_note"] = ("BBBP full-fit 5-fold OOF (as round 4), NOT scaffold split; "
                         "EEG tangent-space+LR OOF on 9 subjects, NOT the CSP protocol.")
    # persist probs for future bin re-analysis
    np.savez_compressed(ROOT / "data/ece_crossdomain_probs.npz",
                        bbbp_p=pb, bbbp_y=yb,
                        eeg_csp_p=eeg_probs[0], eeg_csp_y=eeg_labels[0],
                        eeg_tan_p=eeg_probs[1], eeg_tan_y=eeg_labels[1])
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(f"WROTE {out}  n_bbbp={len(yb)} n_eeg={len(eeg_labels[0])}")
    for sname, s in r["schemes"].items():
        vals = " ".join(f"{n}={v:.4f}" for n, v in s["ece"].items())
        print(f"{sname:7s} {vals} rank=" + ">".join(s["ranking_best_to_worst"]))
    print("stable:", r["ranking_stable"], "distinct:", r["distinct_rankings"])
    return 0


if __name__ == "__main__":
    sys.exit(main())