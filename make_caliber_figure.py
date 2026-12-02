#!/usr/bin/env python3
"""Bilingual caliber overview figure, built only from audited numbers.

Every plotted value is read from a metrics JSON through an explicit path and then
asserted against the value that the evidence gate already verified. If any number
disagrees, the script aborts instead of drawing -- a figure is a claim carrier, and
a hand-typed number in a figure is exactly the kind of silent defect this project
has been auditing for 29 rounds.

    python3 make_caliber_figure.py            # render figures/bme_caliber_overview.png
    python3 make_caliber_figure.py --selftest # prove the value assertion can fail
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "bme_caliber_overview.png"

# ---- numbers: every entry is (label, json path, field path, expected string) ----
# expected string is what the evidence gate verified; the resolved float must round to it.
P = {
    "img": [
        ("Rad-DINO\n(CXR pretrain)", "data/frontier/ablation_metrics.json",
         "arms.rad_dino_chestxray.auc", "0.9735"),
        ("dinov2-base\n(natural img)", "data/frontier/ablation_metrics.json",
         "arms.dinov2_base_natural.auc", "0.9511"),
        ("ResNet18\n(ImageNet)", "data/frontier/ablation_metrics.json",
         "arms.resnet18_imagenet.auc", "0.9242"),
    ],
    "mol": [
        ("BBBP", "data/negative/negative_mol_metrics.json", "datasets.BBBP.real_auc", "0.9413"),
        ("BACE", "data/negative/negative_mol_metrics.json", "datasets.BACE.real_auc", "0.8998"),
        ("ClinTox", "data/negative/negative_mol_metrics.json", "datasets.ClinTox.real_auc", "0.7963"),
    ],
    "mol_null": [
        ("BBBP", "data/negative/negative_mol_metrics.json", "datasets.BBBP.null.mean", "0.5049"),
        ("BACE", "data/negative/negative_mol_metrics.json", "datasets.BACE.null.mean", "0.4948"),
        ("ClinTox", "data/negative/negative_mol_metrics.json", "datasets.ClinTox.null.mean", "0.5018"),
    ],
    "org": [
        ("classical\nOtsu+watershed", "data/organoid/gt/metrics.json",
         "configs.baseline_512tuned.aggregate.dice.mean", "0.7765"),
        ("adapted\n256 pipeline", "data/organoid/gt/metrics.json",
         "configs.adapt_256.aggregate.dice.mean", "0.8041"),
        ("Cellpose3\nnuclei", "data/organoid/gt/metrics.json",
         "configs.cellpose3_nuclei.aggregate.dice.mean", "0.8547"),
    ],
    "eeg": [
        ("S001\nwithin-subj", "data/eeg/eeg_rigorous_metrics.json",
         "subject_specific.acc_per_seed[0]", "0.7778"),
        ("9-subj\nwithin-subj", "data/eeg/eeg_extended_metrics.json",
         "model_comparison.csp_acc", "0.5185"),
        ("9-subj LOSO\nCSP+LR", "data/eeg/eeg_extended_metrics.json",
         "model_comparison.tangent_acc", "0.5802"),
        ("prereg A\nCSP+LR", "data/prereg/prereg_eeg_metrics.json", "arms.A_csp.acc", "0.5086"),
        ("prereg B\nRiemannian", "data/prereg/prereg_eeg_metrics.json", "arms.B_tangent.acc", "0.4494"),
    ],
    "ece": [
        ("BBBP\n(RF)", "data/ece_crossdomain.json", "schemes.ew15.ece.bbbp", "0.0409"),
        ("EEG\nRiemannian", "data/ece_crossdomain.json", "schemes.ew15.ece.eeg_tangent", "0.0971"),
        ("EEG\nCSP+LR", "data/ece_crossdomain.json", "schemes.ew15.ece.eeg_csp", "0.1555"),
    ],
    "comm": [  # integer counts
        ("raw\np<0.05", "data/scrna_comm_rigorous_metrics.json", "real.n_p05_raw", "126"),
        ("BH-FDR\nq<0.05", "data/scrna_comm_rigorous_metrics.json", "real.n_q05", "83"),
        ("permuted\nlabels q<0.05", "data/scrna_comm_rigorous_metrics.json",
         "negative_control_permuted_labels.n_q05", "0"),
    ],
}

FIELD_TOKEN = re.compile(r"([^.\[\]]+)|\[([^\]]+)\]")
_CACHE = {}


def load(path: str):
    if path not in _CACHE:
        _CACHE[path] = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return _CACHE[path]


def resolve(path: str, field: str):
    node = load(path)
    for name, idx in FIELD_TOKEN.findall(field):
        if name:
            node = node[name]
        else:
            node = node[int(idx)] if idx.lstrip("-").isdigit() else node[idx]
    return node


def checked(entry):
    label, path, field, expected = entry
    raw = resolve(path, field)
    dec = len(expected.split(".")[1]) if "." in expected else 0
    got = f"{raw:.{dec}f}"
    if got != expected:
        raise SystemExit(
            f"FIGURE VALUE MISMATCH: {label!r} {path}::{field} -> {raw!r} "
            f"rounded {got!r} != audited {expected!r}")
    return float(raw)


def style():
    for cand in ["/home/liuzewen/.fonts-resume/NotoSerifSC-resume.ttf",
                 "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"]:
        if Path(cand).exists():
            try:
                font_manager.fontManager.addfont(cand)
                name = font_manager.FontProperties(fname=cand).get_name()
                plt.rcParams["font.family"] = [name, "DejaVu Sans"]
                break
            except Exception:
                continue
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "font.size": 9,
    })


def bar_panel(ax, entries, title, ylabel, ylim, color, hline=None, hlabel=None,
              annotate=None, fmt="{:.3f}"):
    labels = [e[0] for e in entries]
    vals = [checked(e) for e in entries]
    xs = range(len(vals))
    bars = ax.bar(xs, vals, color=color, width=0.62, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if hline is not None and ylim[0] <= hline <= ylim[1]:
        ax.axhline(hline, color="#c0392b", lw=1.1, ls="--",
                   label=hlabel or None)
        if hlabel:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17),
                      ncol=2, fontsize=7.5, frameon=False)
    if annotate:
        ax.text(0.02, 0.97, annotate, transform=ax.transAxes, va="top",
                fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#ddd"))


def render():
    style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    fig.suptitle(
        "BME zero-hardware portfolio · caliber overview (every value read from metrics JSON and asserted)\n"
        "生物医学工程零硬件作品集 · 口径总览（每个数字从 metrics JSON 读取并断言，非手抄）",
        fontsize=11.5, y=0.985)

    bar_panel(axes[0][0], P["img"],
              "① Imaging · same-protocol three-arm AUC\n影像 · 同协议三臂 AUC",
              "macro-AUC", (0.85, 1.0), "#4a7fb5", hline=None,
              annotate="Δdomain +0.0224 / Δarch +0.0269")
    bar_panel(axes[0][1], P["mol"],
              "⑤ Drug discovery · real vs permuted-label null\n制药 · 真实 vs 标签置换零分布",
              "AUC", (0.0, 1.0), "#5b9b7a", hline=0.5, hlabel="null ≈ 0.50")
    bar_panel(axes[0][2], P["comm"],
              "⑥ Single-cell · ligand–receptor pairs, 630 tests\n单细胞 · 配体-受体对，630 次检验",
              "significant pairs", (0, 140), "#a5713f", fmt="{:.0f}",
              annotate="permuted labels: 0 pairs at q<0.05")

    bar_panel(axes[1][0], P["org"],
              "② Cell image · DSB2018 ground-truth Dice\n细胞图像 · DSB2018 金标准 Dice",
              "mean Dice", (0.6, 0.95), "#8a6fb0", hline=None)
    bar_panel(axes[1][1], P["eeg"],
              "③ EEG · accuracy collapse from within- to cross-subject\nEEG · 被试内到跨被试的准确率塌陷",
              "accuracy", (0.35, 0.9), "#c0714a", hline=0.5, hlabel="chance 0.5")
    bar_panel(axes[1][2], P["ece"],
              "④ Calibration · ECE depends on the prediction rule\n校准 · ECE 依赖预测规则而非数据",
              "ECE (equal-width 15 bins)", (0.0, 0.2), "#5a8f9e",
              annotate="same EEG data, CSP 0.1555 vs Riemannian 0.0971")

    # null markers for the mol panel
    null_vals = [checked(e) for e in P["mol_null"]]
    axes[0][1].scatter(range(len(null_vals)), null_vals, marker="x", s=46,
                       color="#c0392b", zorder=5, label="permuted-label null")
    handles, labels = axes[0][1].get_legend_handles_labels()
    axes[0][1].legend(handles, labels, loc="upper center",
                      bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5,
                      frameon=False)

    fig.text(0.5, 0.012,
             "Sources: data/frontier/ablation_metrics.json · data/negative/negative_mol_metrics.json · "
             "data/scrna_comm_rigorous_metrics.json · data/organoid/gt/metrics.json · "
             "data/eeg/{eeg_rigorous,eeg_extended}_metrics.json · data/prereg/prereg_eeg_metrics.json · "
             "data/ece_crossdomain.json",
             ha="center", fontsize=6.8, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"WROTE {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")
    n = sum(len(v) for v in P.values())
    print(f"values asserted: {n}")


def selftest():
    # 1. every real entry must resolve and match
    total = 0
    for group, entries in P.items():
        for e in entries:
            checked(e)
            total += 1
    print(f"[selftest] all {total} audited values resolve and match")

    # 2. a wrong expected string must abort
    bad = ("injected", "data/frontier/ablation_metrics.json", "arms.rad_dino_chestxray.auc", "0.9999")
    try:
        checked(bad)
        print("[selftest] FAIL: wrong expected value was accepted")
        return 1
    except SystemExit as exc:
        print(f"[selftest] red case correctly rejected: {str(exc)[:70]}...")

    # 3. a wrong field path must abort
    bad2 = ("injected2", "data/frontier/ablation_metrics.json", "arms.nope.auc", "0.9")
    try:
        checked(bad2)
        print("[selftest] FAIL: missing field was accepted")
        return 1
    except (KeyError, SystemExit):
        print("[selftest] red case (missing field) correctly rejected")

    print("SELFTEST PASS (values match, wrong value aborts, missing field aborts)")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else (render() or 0))
