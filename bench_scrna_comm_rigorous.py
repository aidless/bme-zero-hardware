#!/usr/bin/env python3
"""Round 27: rigorous cell-cell communication -- BH-FDR + permutation null.

Round 2 claimed '126 significant LR pairs (p<0.05)' from adv_scrna_communication.py,
but that script's pval = (null >= obs).mean(axis=0) is per-cell p<0.05 with NO
multiple-testing correction across 7*7*15 = 735 sender/receiver/pair tests.

This round:
  1. recompute the same observed/null statistics on the same processed_advanced.h5ad;
  2. apply BH-FDR across all off-diagonal tests;
  3. negative control: how many 'significant' pairs appear when the observed
     labels are themselves a permutation (exchangeability should give ~0 at FDR q<0.05).

No claim beyond stdout/JSON.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scanpy as sc

ROOT = Path(__file__).resolve().parent
SEED = 42
NPERM = 1000
LR = [("CCL5","CCR5"),("CCL3","CCR5"),("CCL4","CCR5"),("IL7","IL7R"),
      ("IFNG","IFNGR1"),("TNF","TNFRSF1A"),("TGFB1","TGFBR1"),
      ("CD40LG","CD40"),("CTLA4","CD86"),("PDCD1","CD274"),
      ("LGALS9","HAVCR2"),("LAG3","HLA-DRA"),("MIF","CD74"),
      ("CD74","MIF"),("LGALS1","CD69")]


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        i = n - rank  # 0-based position in sorted order
        val = min(prev, p[order[i]] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return q


def compute(a, labels, rng, nperm):
    ctypes = sorted(set(labels))
    X = a.raw.X.toarray() if hasattr(a.raw.X, "toarray") else np.asarray(a.raw.X)
    genes = list(a.raw.var_names)
    gi = {g: i for i, g in enumerate(genes)}
    lib = X.sum(axis=1, keepdims=True)
    Xn = np.log1p(X / lib * 1e4)
    L = np.column_stack([Xn[:, gi[l]] for l, r in LR])
    R = np.column_stack([Xn[:, gi[r]] for l, r in LR])
    K = len(LR)

    def cm(M, lab):
        out = np.zeros((len(ctypes), M.shape[1]))
        for i, c in enumerate(ctypes):
            out[i] = M[lab == c].mean(axis=0)
        return out

    lm, rm = cm(L, labels), cm(R, labels)
    obs = lm[:, None, :] * rm[None, :, :]
    null = np.empty((nperm, len(ctypes), len(ctypes), K))
    for p in range(nperm):
        sh = rng.permutation(labels)
        null[p] = cm(L, sh)[:, None, :] * cm(R, sh)[None, :, :]
    pval = (null >= obs).mean(axis=0)
    s_idx, r_idx, k_idx = [], [], []
    for s in range(len(ctypes)):
        for r in range(len(ctypes)):
            if s == r:
                continue
            for k in range(K):
                s_idx.append(s); r_idx.append(r); k_idx.append(k)
    flat_p = np.array([pval[s, r, k] for s, r, k in zip(s_idx, r_idx, k_idx)])
    q = bh_fdr(flat_p)
    n_tests = len(flat_p)
    return {
        "n_cells": int(a.n_obs), "n_types": len(ctypes), "n_tests": n_tests,
        "n_p05_raw": int((flat_p < 0.05).sum()),
        "n_q05": int((q < 0.05).sum()),
        "min_p": float(flat_p.min()), "min_q": float(q.min()),
        "top": sorted(
            [(float(obs[s, r, k]), ctypes[s], ctypes[r], LR[k][0], LR[k][1],
              float(pval[s, r, k]), float(qq))
             for (s, r, k, qq) in zip(s_idx, r_idx, k_idx, q)],
            key=lambda x: -x[0])[:5],
    }


def selftest():
    p = np.array([0.001, 0.02, 0.03, 0.2, 0.6, 0.9])
    q = bh_fdr(p)
    assert all(q[i] <= q[i+1] for i in range(len(q)-1)), q
    # BH q can exceed p (factor n/rank); require q monotonic and q>=p at the smallest p
    assert q[0] >= p[0] and q[-1] >= p[-1] - 1e-12, q
    # all-uniform -> almost no q<0.05
    rng = np.random.default_rng(0)
    q2 = bh_fdr(rng.uniform(size=1000))
    assert (q2 < 0.05).sum() <= 2, (q2 < 0.05).sum()
    print("SELFTEST PASS: BH monotone / uniform null yields <=2 discoveries")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--nperm", type=int, default=NPERM)
    ap.add_argument("--output", default="data/scrna_comm_rigorous_metrics.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    sc.settings.verbosity = 0
    a = sc.read_h5ad(ROOT / "data/pbmc3k/processed_advanced.h5ad")
    labels = a.obs["cell_type"].astype(str).values
    rng = np.random.default_rng(SEED)
    real = compute(a, labels, rng, args.nperm)
    # negative control: permuted labels as 'observed'
    rng2 = np.random.default_rng(SEED + 1)
    null_ctrl = compute(a, rng2.permutation(labels), rng2, args.nperm)
    payload = {
        "protocol": f"{args.nperm} label permutations, BH-FDR across all off-diagonal tests",
        "real": real,
        "negative_control_permuted_labels": null_ctrl,
        "verdict": {
            "real_min_q": real["min_q"],
            "null_min_q": null_ctrl["min_q"],
            "real_n_q05": real["n_q05"],
            "null_n_q05": null_ctrl["n_q05"],
            "pipeline_clean": null_ctrl["n_q05"] == 0,
        },
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")
    print(f"real: tests={real['n_tests']} p<0.05={real['n_p05_raw']} q<0.05={real['n_q05']} minp={real['min_p']:.5f} minq={real['min_q']:.4f}")
    print(f"null: p<0.05={null_ctrl['n_p05_raw']} q<0.05={null_ctrl['n_q05']} minp={null_ctrl['min_p']:.5f} minq={null_ctrl['min_q']:.4f}")
    print("top:", [(round(t[0], 3), t[1], t[2], t[3]+"-"+t[4], round(t[6], 4)) for t in real["top"][:5]])
    return 0


if __name__ == "__main__":
    sys.exit(main())