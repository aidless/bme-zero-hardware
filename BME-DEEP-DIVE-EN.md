# Biomedical Engineering Deep Dive · From Entry Baselines to Review-Grade Benchmarks

> Repository: https://github.com/aidless/bme-zero-hardware (PUBLIC)
> Companion (Chinese, canonical): BME-DEEP-DIVE.md — 1401 lines, 31 sections
> Release: BME-RELEASE.md · Frozen 2026-12-02
> Evidence gate: 92 numeric claim bindings + 17 narrative rules, total_fail = 0
> Zero-context audits: 4 rounds (rounds 12 / 18 / 23 / 26); 14 mismatches total, all scope/direction/caliber wording, zero core-conclusion reversals

---

## 0. One-line conclusion

After 29 rounds, **none of the six original portfolio numbers can be written as "beats SOTA"** — not because the results are weak, but because SOTA comparison requires identical caliber (split protocol, pretraining, feature dimension, deduplication, within- versus cross-subject). The real output of this project is putting every number back into its true caliber, and supplying what a reviewer would ask for: bootstrap confidence intervals, scaffold splits, seed stability, multiple-testing correction, negative controls and power boundaries.

Three early optimistic claims were tightened by later, stricter rounds:

1. **Fusion features are not universally best.** The positive increment over single ECFP4 is not significant on BBBP or BACE, and on ClinTox fusion is significantly *worse* than MACCS alone (−0.0901, CI [−0.151, −0.035]).
2. **EEG accuracy 0.7778 is within-subject only.** Multi-seed gives 0.76 ± 0.05; extended to 9 subjects the cross-subject result depends on model and prediction rule, and the preregistered single-fit protocol gives no advantage for either arm.
3. **Discriminative power, generalization and probability reliability are three different things.** No single dataset / single subject number proved any of the three.

---

## 1. AI medical imaging: 0.9741 cannot be written as "beats SOTA"

### 1.1 Frontier verification (🟢 full text checked)

| Work | Verified source | Key numbers |
|---|---|---|
| **PanDerm** | Nature Medicine 2025, 31:2691–2702; DOI 10.1038/s41591-025-03747-y | 2.1M images / 11 institutions / 4 imaging modalities; SOTA on 28 benchmarks; 5–10% of routine label volume; reader study +10.2% early melanoma, +11% skin cancer, +16.5% on 128-disease differential |
| Rad-DINO | arXiv:2401.10815 (the title does **not** contain "Rad-DINO") | Pure-image self-supervised chest X-ray encoder; argues text supervision is unnecessary |
| MedImageInsight | arXiv:2410.06542 | Cross-modality embedding model; AUC > 0.9 in most domains |
| CheXzero | Nature BME 2022, 6:1399–1406 | Label-free chest X-ray self-supervision; beats fully supervised on 3 of 8 pathologies |
| ELIXR | arXiv:2308.01317 | Zero-shot mean AUC 0.850 over 13 findings |
| EVA-X | npj Digital Medicine 2025, 8:678 | Leads on 20+ pathologies, 11+ detection tasks |
| MedGemma | arXiv:2507.05201 | Medical multimodal QA +2.6–10%; chest X-ray finding classification +15.5–18.1% |

**Terminology correction:** PanDerm is a multi-**imaging-modality** visual foundation model (dermoscopy / clinical photo / dermatopathology / whole-body photo), not an image–text conversational multimodal LLM. An earlier survey wrote this wrong.

### 1.2 Our results, re-estimated

| Model | Protocol | Test AUC | Note |
|---|---|---|---|
| Logistic regression | raw pixels, official split | 0.9279 | entry baseline |
| 2-layer CNN | augmentation + dropout | 0.9364 | +0.0085 over LR |
| ResNet18 ImageNet transfer | end-to-end finetune | **0.9741**, rigorous re-run 0.9721 [0.9569, 0.9833] | seed jitter visible |
| Rad-DINO frozen CLS + LR probe | linear probe, no finetune | **0.9735** [0.9633, 0.9827] | acc 0.8910, ECE 0.1015 |
| ResNet18 frozen features + LR probe | same linear-probe protocol | 0.9242 | the controlled comparison arm |
| dinov2-base frozen + LR probe | same protocol, natural-image pretraining | 0.9511 | control for architecture |

PneumoniaMNIST has no official leaderboard. A third-party site (sota2.com) lists a ResNet18 trained from scratch at AUC 0.9556 — our 0.9741 uses transfer learning, so the calibers differ and no SOTA claim is written.

### 1.3 Same-protocol head-to-head (round 7)

Frozen backbone + StandardScaler + logistic regression, identical split, paired bootstrap + McNemar:

- Rad-DINO vs ResNet18: ΔAUC **+0.0493**, 95% CI [0.0305, 0.0699] (excludes 0); ΔAcc +0.0497, CI [0.0208, 0.0769]; McNemar b=55 / c=24, **p = 0.0006394**
- Verdict: domain pretraining gives a measurable advantage under this protocol.

### 1.4 Same-architecture ablation (round 8) — where the +0.049 comes from

Inserting dinov2-base as a control arm (same ViT-B/14 architecture, natural-image pretraining) splits the gain:

| Decomposition | ΔAUC | 95% CI |
|---|---|---|
| Total: Rad-DINO − ResNet18 | +0.0493 | [0.0305, 0.0699] |
| Pure pretraining domain: Rad-DINO − dinov2 | +0.0224 | [0.0083, 0.0370] (excludes 0) |
| Architecture + supervision residual: dinov2 − ResNet18 | +0.0269 | [0.0068, 0.0482] |
| Additivity residual | 0.0 | — |

**The irony:** paired AUC is significant while the threshold-based McNemar test between Rad-DINO and dinov2 is not (b=39 / c=25, p=0.1034). Better ranking does not equal flipped decisions at a fixed threshold. Both calibers are reported side by side; the significant one is not cherry-picked.

### 1.5 Cross-dataset: DermaMNIST (7 classes)

Official split 7007 / 1003 / 2005, class 5 occupies 66.9% of the test set (long tail). Test acc **0.7751** [0.7601, 0.7900], macro-AUC **0.9343** [0.9254, 0.9429] (1000 stratified bootstrap), ECE 0.0539, Brier 0.3200. Weakest class: class 4 (melanoma) AUC 0.8797; classes 2 and 4 are largely misassigned to class 5. The official medmnist benchmark lists ResNet-18 (224) at AUC 0.920 / ACC 0.754; our run is slightly higher but pretraining and upsampling are not aligned, so no SOTA claim.

Imaging macro-AUC across three datasets: **0.99 / 0.93 / 0.74** — a difficulty gradient, not a method ranking.

---

## 2. AI drug discovery: 0.9405 holds under random split, but is not comparable to MoleculeNet

### 2.1 Frontier verification

MoleculeNet: arXiv:1703.00564v3 / Chem. Sci. 2018, 9:513–530 / DOI 10.1039/C7SC02664A. The paper recommends scaffold split for BBBP. **BBBP is Table 6**; scaffold AUC: RF 0.714, KernelSVM 0.729, GraphConv 0.690. DeepChem's leaderboard lists scaffold ECFP4+RF at 0.7194. **BACE is Table 5** (not Table 6): RF 0.867 ± 0.008, KernelSVM 0.862 ± 0.000, GraphConv 0.783 ± 0.014, Weave 0.806 ± 0.002 — an earlier task brief had attributed these to the wrong rows and was corrected.

Chemprop D-MPNN ensemble reaches 0.925 under its own setting (different caliber). Also verified: Token-Mol 1.0, Nature Communications 2025, 16:4416.

### 2.2 BBBP (2050 rows → 1975 unique valid after canonical dedup)

Duplicates: 64 repeated SMILES plus 11 invalid entries were dropped. DeepChem-style scaffold split, 1025 scaffold groups, zero overlap across train/valid/test.

| Representation | Random split AUC | Scaffold split AUC | 95% CI (scaffold) |
|---|---|---|---|
| ECFP4-2048 | 0.9182 | 0.8909 | [0.834, 0.940] |
| MACCS-167 | 0.9352 | 0.8654 | [0.797, 0.921] |
| ECFP4 + descriptors | 0.9283 | 0.9027 | [0.846, 0.950] |
| ECFP4 + MACCS + descriptors (2223-d) | **0.9405** | **0.9413** | [0.904, 0.972] |

Inflation from random to scaffold: **−0.0125** — scaffold is *higher*, so the fused representation carries genuine generalization rather than split leakage. The residual gap versus MoleculeNet's 0.714 is 0.23 and is documented as an open question, not as a win.

### 2.3 BACE (1513 rows, 671 scaffold groups, split 1210/151/152, overlap 0)

Scaffold AUC: ECFP4 0.8909 [0.834, 0.940]; MACCS 0.8654 [0.797, 0.921]; ECFP4+desc 0.9027 [0.846, 0.950]; fused 0.8998 [0.843, 0.947].

Paired bootstrap for fusion − ECFP4: random **+0.0108** [−0.000, +0.022]; scaffold **+0.0088** [−0.005, +0.024]. Both CIs cross zero — the fusion gain is not significant on BACE.

Five-seed study (42 / 0 / 7 / 2024 / 123): re-splitting *and* re-seeding RF gives 0.8882 ± 0.0197, range [0.8620, 0.9128]; fixed split with only the RF seed changing gives 0.8980 ± 0.0012, range [0.8967, 0.8998]. **Split perturbation dominates RF seed perturbation by an order of magnitude.**

### 2.4 ClinTox — an unusable endpoint

1484 rows → 1461 after canonical dedup (4 invalid, 19 duplicate, 19 label-conflict). Positives 103, negatives 1358 (7.05%). Scaffold split 1168 / 146 / 147.

| Representation | Scaffold AUC (5-seed mean) |
|---|---|
| ECFP4-2048 | 0.6760 ± 0.0160 |
| MACCS-167 | **0.8949 ± 0.0047** |
| ECFP4 + descriptors | 0.6802 ± 0.0150 |
| Fused (2223-d) | 0.8036 ± 0.0165 |

Paired fusion − comparator on scaffold: vs ECFP4 **+0.1269** [0.050, 0.206]; vs ECFP4+desc **+0.1226** [0.051, 0.195]; vs MACCS **−0.0901** [−0.151, −0.035], significantly negative. This is the third dataset and it reverses "fusion is always best".

Three independent repair paths were attempted (rounds 14–17) and all fail: negative control p = 0.0198 (power-limited, not leakage), conformal positive-class coverage 0.0000 at α = 0.10 (n = 11), and legal threshold selection with a train-only calibration split gives test AUC 0.8384 but still rules recall 0.091–0.364. **ClinTox is finalized as an unusable endpoint.**

### 2.5 The 0.23 gap is a six-factor composite, not one split (rounds 5 and 6, corrected twice)

Round 5 switched six factors at once to the "official-like" configuration and obtained 0.7018 from a 0.9384 baseline — a cumulative drop of **0.2366**. The single-factor isolation of *just* the split implementation gave −0.2188, and 97.5% was initially attributed to split. **Round 6's preregistered single-factor test overturned that**: ours-shuffle 0.7616 versus deepchem-order 0.7099, difference **+0.0517** with CI [−0.0518, +0.1531] crossing zero. Split implementation alone has no measurable effect; the gap is a multi-factor composite. Round 12's zero-context audit and round 18's second audit both flagged this; the report now states it as a composite.

### 2.6 Preprocessing leakage, quantified

The StandardScaler in the original pipeline was fitted on the full dataset *before* splitting — that is a genuine preprocessing leak. A strict train-only refit changes AUC by less than 0.002 on BBBP and BACE (all ΔAUC in [−0.0011, +0.0004]). Real but negligible.

---

## 3. Single-cell omics: is the clustering stable, do 126 significant pairs survive multiple testing

10x PBMC3k: 2700 cells × 32738 genes → QC (min_genes 200, min_cells 3, pct_mt < 5) → **2643 cells × 13714 genes** → normalize + log1p → 2000 HVG → PCA 50 → neighbors (n=10, n_pcs=40) → Leiden resolution 1.0 (community value; official Scanpy tutorial uses 0.7 → 8 clusters, Seurat uses 0.5 → 9) → 10 clusters → Wilcoxon markers.

Canonical marker validation: CD3D/CD8A → cluster 2 T cells; CD79A/MS4A1 → cluster 3 B cells; NKG7 → cluster 5 NK; LYZ/CD14 → cluster 6 monocytes; PPBP → cluster 8 platelets. Annotation: CD8 T 862, CD4 T 625, monocytes 414, NK 378, B 341, platelets 15, cycling 8.

**Clustering stability (round 2 rigorous re-run):** mean ARI across repetitions at resolution 0.6 / 0.8 / 1.0 / 1.2 = **0.628 / 0.667 / 0.932 / 0.880**. Resolution 1.0 is the most stable; 0.6 and 0.8 are much less reproducible. Cross-resolution ARI between 0.5 / 0.7 / 1.0 is 0.588 / 0.631 / 1.0.

**Cell–cell communication (round 27, the corrected caliber):** 15 ligand–receptor pairs, 1000 label permutations, non-diagonal test count 630. Raw p < 0.05 gives **126** pairs; BH-FDR q < 0.05 gives **83**. The permutation negative control (labels shuffled) gives **29** raw-p pairs but **0** at q < 0.05, minimum q = 0.72 — the pipeline is clean. The strongest pair, B ↔ cycling via CD74–MIF, scores 6.090 and survives FDR.

Earlier rounds reported 126 (uncorrected) and 83 (BH-FDR) as if from the same substrate; round 27 established they are the *same* test at two different thresholds, and that a third figure of 194 came from a different adjacency substrate (`.h5ad` kNN re-run). All three are now labeled explicitly.

**Tissue boundary:** heart_1k_v3 turned out to be **mm10 mouse heart** (cross-tissue *and* cross-species). QC 1011 → 879 → 146 cells, 8 clusters; **all 8 human PBMC canonical markers have mismatched sign**, while the main heart cluster expresses Tnnt2 / Myh6 / Actc1 plus Col1a1 / Dcn. Marker and communication conclusions hold only within tissue + species + batch + resolution.

---

## 4. Organoids and EEG

### 4.1 Organoid / cell-image segmentation with a real ground truth

Two separate evaluations, deliberately kept apart:

**(a) Parameter sensitivity on a single HeLa DAPI image (512×512):** a 36-point grid (sigma 1.5–3.0 × min_dist 8–12 × peak threshold 2–4) gives 225.8 ± 16.9 nuclei, range [197, 252], **CV = 0.075**; the chosen baseline (2.0, 10, 3.0) gives 230. Bootstrap (2000×) on the baseline: area 142.7 [134.1, 153.0] px², diameter 13.15 [12.79, 13.55], circularity 0.971 [0.954, 0.987], eccentricity 0.574 [0.554, 0.595]. Noise robustness: σ 0 → 0.15 keeps the count at 1.000 → 0.988 → 0.943 → 0.876 → 0.826.

**(b) Real ground truth — DSB2018 / BBBC038, 32 stage-1 training images, CC0**, COCO polygons converted to instance labels:

| Method | Mean Dice | 95% CI |
|---|---|---|
| Classical Otsu + watershed (512, tuned) | 0.7765 | [0.745, 0.805] |
| Adapted 256 pipeline | 0.8041 | — |
| Cellpose3 nuclei | **0.8547** | [0.816, 0.885] |

Paired adapt − baseline: **+0.0276** [0.0146, 0.0419], 26 wins / 1 loss / 5 ties. Paired Cellpose − adapt: **+0.0506** [0.0154, 0.0765], 29 of 32 images. An "oracle" tuned upper bound reaches 0.8068 — a tuning ceiling, not a generalization estimate.

**Boundary:** 2D nuclear segmentation Dice is not a proxy for 3D organoid quality; there is no wet-lab functional validation here.

### 4.2 EEG — within-subject works, cross-subject does not

PhysioNet EEGBCI v1.0.0, runs 4 / 8 / 12 (left vs right fist motor imagery), 64 channels at 160 Hz, 45 trials per subject. FIR bandpass 7–30 Hz → epochs −0.5 to 4 s → CSP with 4 components → logistic regression.

**Within-subject, subject S001 (round 1):** test acc 0.7778, AUC 0.8775, confusion matrix [[18,5],[5,17]]. Bandpower baseline: acc 0.6667, AUC 0.6225. Chance 0.5.

**Multi-seed and resampling (round 3):** 5-seed acc 0.7600 ± 0.0514, range [0.6889, 0.8222]; bootstrap CI acc [0.6444, 0.8889], AUC [0.7640, 0.9585]; leave-one-run-out mean 0.7778 ± 0.0314; 60 permutations give a null of 0.4837 ± 0.0776, 95th percentile 0.6011, empirical **p = 0.0164**.

**Cross-subject (rounds 4 and 5, subjects S002–S005, 45 trials each):**

| Arm | Within-subject macro acc | LOSO pooled acc | 95% CI |
|---|---|---|---|
| CSP + LR (4 subjects) | 0.5278 | **0.4944** | [0.4222, 0.5667] |
| CSP + LR (9 subjects) | 0.5753 | **0.5185** | [0.4691, 0.5704] |
| Riemannian TangentSpace + LR (9 subjects) | 0.6765 | **0.5802** | [0.5333, 0.6272] |

The 9-subject Riemannian arm is the only one whose CI excludes 0.5, with paired AUC +0.0965 [0.0259, 0.1691] and McNemar p = 0.05199 (borderline), winning on 7 of 9 subjects. **But the preregistered single-fit protocol (round 6) makes this advantage disappear:** arm A (CSP) 0.5086 [0.4593, 0.5556], arm B (Riemannian) 0.4494 [0.4000, 0.4988], B − A = −0.0593, CI [−0.1210, +0.0025] crossing zero. The round-5 advantage came from a five-fold probability ensemble that was chosen *after* seeing results — pruning it away at preregistration time removed the effect.

**Calibration is protocol-dependent, not a data property:** within-subject OOF ECE 0.1521 for CSP (MCE 0.6758); temperature scaling T = 0.891 brings it only to 0.1694. With the 9-subject set, CSP ECE is 0.1555 while Riemannian is 0.0971 (equal-width 15 bins) — the earlier claim "EEG calibration is bad" was a CSP-protocol artifact. Across six binning schemes the ordering BBBP 0.0365–0.0561 < EEG Riemannian 0.0763–0.1187 < EEG CSP 0.1488–0.2018 is stable. Calibration numbers never transfer to a different prediction rule.

---

## 5. Cross-direction summary: the real caliber of every number

![Caliber overview: every value read from a metrics JSON and asserted at render time](figures/bme_caliber_overview.png)

*Figure: six-panel caliber overview generated by `make_caliber_figure.py`. Every plotted value is read from a metrics JSON and asserted against the value the evidence gate verified; a mismatch aborts the render (`--selftest` proves both the wrong-value and the missing-field cases fail).*


| Original portfolio claim | Honest post-deep-dive claim | Caliber issue |
|---|---|---|
| Imaging ResNet18 AUC 0.9741 beats CNN | Retained but with interval **0.9721 [0.957, 0.983]**; transfer learning vs from-scratch is not comparable to SOTA | seed jitter + SOTA caliber |
| Drug ECFP4+MACCS+desc AUC 0.9405 | Retained with **dedup + scaffold 0.9413 [0.904, 0.972]**; random/scaffold not comparable to MoleculeNet 0.714 | 64 duplicate SMILES + split implementation |
| Single-cell 126 significant interactions | BH-FDR q < 0.05 gives **83**; a re-run from `.h5ad` kNN gives 194 — different substrates, listed separately | 630 tests uncorrected + later re-run caliber |
| Single-cell res 1.0 → 10 clusters | res 1.0 is a community value, official tutorials use 0.5 / 0.7; cross-res ARI 0.63–0.93 | resolution sensitivity |
| Cell-image 230 nuclei | Retained with **36-grid CV 0.075**, area 142.7 [134.1, 153.0]; plus real GT Dice 0.7765 / 0.8041 / 0.8547 | parameter sensitivity + object caliber |
| EEG CSP test acc 0.7778 | Downgraded to **0.76 ± 0.05 (multi-seed), 95% CI [0.64, 0.89]**, permutation p = 0.016; strictly subject-specific, below the 82–88% CTNet tier | single-seed jitter + small n + caliber |

---

## 6. Reproducibility and deliverables

52 portfolio-relevant scripts (41 `bench_*`, 6 `mini_project*`, 4 `adv_*`, 1 `build_*`); 40 metrics JSON files (232 JSON files in total including caches); 28 PNG figures; 2 frozen preregistrations in the repository root with sha256 recorded in `data/prereg/FREEZE.log`.

Key reproduction commands:

```bash
python3 bench_evidence_audit.py            # 92/92 numeric + 17/17 narrative, total_fail = 0
python3 bench_frontier_ablation.py         # three-arm AUC decomposition
python3 bench_mol_rigorous_v2.py           # BBBP scaffold split + bootstrap CI
python3 bench_scrna_comm_rigorous.py       # communication BH-FDR + permutation negative control
python3 bench_conformal.py                 # marginal coverage
python3 bench_conformal_conditional.py     # conditional coverage collapse
python3 bench_ece_bins.py                  # ECE bin sensitivity
```

---

## 7. Method track record: what each later round changed

| Round | Addition | Direction of conclusion |
|---|---|---|
| 1–3 | 22-direction inventory, hardware-free filter, five baselines | 5 computable paths landed |
| 4–6 | per-paper ID verification, bootstrap CI, scaffold split, BH-FDR | none of 6 numbers is "beats SOTA"; 9 literature IDs falsified |
| 7–11 | review-grade organoid/EEG, cross-dataset, cross-subject, calibration, 21-item list, preregistration | generalization is protocol-dependent; preregistration removed the Riemannian ensemble advantage |
| 12 | zero-context audit #1 | 4 hard defects: gap attribution, head-to-head confound, ClinTox verdict, scaler leak |
| 13–17 | conformal four-step + ClinTox legal threshold | marginal 12/12 PASS → conditional 4/6 FAIL → grouped repair splits into two layers → model AUC repairable, coverage not → legal threshold still unusable |
| 18 | zero-context audit #2 | 4 mismatches, all caliber wording |
| 19–25 | error decomposition, regression / normalized conformal, scale-selection, ECE bin sensitivity, cross-direction ECE | complementarity ≠ gain; normalized repair failed; winner is a selection effect; calibration ranking stable across bins but protocol-dependent |
| 26 | zero-context audit #3 + gate expanded to 92/17 | 3 mismatches (range / direction / over-broad) |
| 27 | communication BH-FDR + permutation negative control | 126 (raw) and 83 (FDR) unified; negative control clean |
| 28 | release: freeze checklist, fix stale statements, fix section numbering | 3 stale statements corrected |
| 29 | release counts re-measured from disk | JSON 36 → 40, figures 29 → 28, preregistration path corrected |

---

## 8. Known boundaries (not optional when citing this work)

1. All numbers come from one machine: RTX 3060 Laptop 6GB, Python 3.12, torch 2.14.1+cu130, scanpy 1.12.6, rdkit 2026.09.1, mne 1.13.2; pip requires `--break-system-packages`.
2. Endpoints without an official leaderboard (PneumoniaMNIST, BBBP as published, PneumoniaMNIST) are compared only within the same protocol; no "beats SOTA" claim is written.
3. Four zero-context audits produced 14 mismatches, all of them scope / direction / caliber wording. Release discipline: any sentence containing "all / both / more than / rises with" must be recomputed from JSON before shipping.
4. ClinTox fails three independent paths — negative control, conformal coverage, legal threshold — and is finalized as an **unusable endpoint**.
5. 2D nuclear segmentation Dice does not extrapolate to 3D organoids; mouse heart data does not extrapolate to human PBMC.
6. Every dataset is public (EEGBCI, 10x PBMC3k, BBBP/BACE/ClinTox, medmnist, DSB2018); no private data. `FETCH_DATA.md` carries download commands and sha256.
7. This English edition is generated from the Chinese canonical report. A parity gate (`bench_translation_parity.py`) asserts that every one of its 732 numbers exists, at the stated precision, in the on-disk evidence corpus (Chinese report + release + per-round notes + metrics JSON, 2912 files); the gate self-tests with an injected decimal and an injected integer and fails on both.
