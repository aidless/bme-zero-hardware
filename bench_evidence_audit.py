#!/usr/bin/env python3
"""第十一轮：报告证据链一致性审计。

把 BME-DEEP-DIVE.md 里的关键数字逐条绑定到落盘 JSON 字段，机器验证：
  1. JSON 实值按报告精度舍入后，该字符串确实出现在报告正文（报告没写错/没漂移）；
  2. 每个被审计的 claim 都有明确的 JSON 来源路径（可复算，非记忆）。
不做模糊匹配：数值以报告采用的位数 round，字符串精确 in 报告文本。

运行： python3 bench_evidence_audit.py
      python3 bench_evidence_audit.py --selftest
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.cwd()
REPORT = ROOT / "BME-DEEP-DIVE.md"
OUT = ROOT / "data" / "evidence_audit" / "evidence_audit_metrics.json"

# (claim_id, 报告展示串, json文件, 字段路径点分, 报告精度位数)
CLAIMS = [
    # --- 影像 DermaMNIST（第三节/第四节）---
    ("derma.test_auc",       "0.9343", "data/derma_rigorous_metrics.json", "test.macro_auc", 4),
    ("derma.test_acc",       "0.7751", "data/derma_rigorous_metrics.json", "test.accuracy", 4),
    ("derma.val_auc",        "0.9385", "data/derma_rigorous_metrics.json", "protocol.selected.val_macro_auc", 4),
    ("derma.ece",            "0.0539", "data/derma_rigorous_metrics.json", "test.calibration.ece", 4),
    ("derma.weakest_auc",    "0.8797", "data/derma_rigorous_metrics.json", "test.weakest_class_auc", 4),
    # --- 阴性对照 分子（第十二节）---
    ("negmol.bbbp.real",     "0.9413", "data/negative/negative_mol_metrics.json", "datasets.BBBP.real_auc", 4),
    ("negmol.bbbp.nullstd",  "0.0446", "data/negative/negative_mol_metrics.json", "datasets.BBBP.null.std_sample", 4),
    ("negmol.bace.real",     "0.8998", "data/negative/negative_mol_metrics.json", "datasets.BACE.real_auc", 4),
    ("negmol.bace.nullstd",  "0.0478", "data/negative/negative_mol_metrics.json", "datasets.BACE.null.std_sample", 4),
    ("negmol.clintox.real",  "0.7963", "data/negative/negative_mol_metrics.json", "datasets.ClinTox.real_auc", 4),
    ("negmol.clintox.nullstd","0.0987","data/negative/negative_mol_metrics.json", "datasets.ClinTox.null.std_sample", 4),
    # --- 阴性对照 影像（第十二节，已落盘）---
    ("negimg.pneumo.real",   "0.9242", "data/negative/negative_imaging_metrics.json", "datasets.pneumoniamnist.real_auc", 4),
    ("negimg.pneumo.nullmean","0.5006","data/negative/negative_imaging_metrics.json", "datasets.pneumoniamnist.null_mean", 4),
    ("negimg.derma.real",    "0.8834", "data/negative/negative_imaging_metrics.json", "datasets.dermamnist.real_auc", 4),
    ("negimg.derma.nullmean","0.5000", "data/negative/negative_imaging_metrics.json", "datasets.dermamnist.null_mean", 4),
    # --- 功效定量化（第十三节）---
    ("power.bbbp.mde",       "0.1110", "data/power/power_mde_metrics.json", "datasets.BBBP.mde.mde_auc_excess_at_80pct_power", 4),
    ("power.clintox.mde",    "0.2455", "data/power/power_mde_metrics.json", "datasets.ClinTox.mde.mde_auc_excess_at_80pct_power", 4),
    ("power.clintox.ratio",  "1.20",   "data/power/power_mde_metrics.json", "datasets.ClinTox.mde.excess_over_mde_ratio", 2),
    ("power.clintox.reqn",   "2873",   "data/power/power_mde_metrics.json", "datasets.ClinTox.sample_size.n_total", 0),
    # --- 前沿/消融（第七、八节）---
    ("ablation.raddino",     "0.9735", "data/frontier/ablation_metrics.json", "arms.rad_dino_chestxray.auc", 4),
    ("ablation.dinov2",      "0.9511", "data/frontier/ablation_metrics.json", "arms.dinov2_base_natural.auc", 4),
    ("ablation.resnet18",    "0.9242", "data/frontier/ablation_metrics.json", "arms.resnet18_imagenet.auc", 4),
    ("ablation.domain",      "0.0224", "data/frontier/ablation_metrics.json", "decomposition.domain_raddino_minus_dinov2.point", 4),
    ("ablation.arch",        "0.0269", "data/frontier/ablation_metrics.json", "decomposition.arch_residual_dinov2_minus_resnet18.point", 4),
    ("ablation.mcnemar_p",   "0.1034", "data/frontier/ablation_metrics.json", "mcnemar_raddino_vs_dinov2.p", 4),
    ("raddino.test_auc",     "0.9735", "data/frontier/raddino_metrics.json", "test.auc", 4),
    ("raddino.test_ece",     "0.1015", "data/frontier/raddino_metrics.json", "test.ece15", 4),
    ("head2h.auc_diff",      "0.0493", "data/frontier/headtohead_metrics.v2final.json", "paired_diff_rad_dino_minus_resnet18.auc_diff", 4),
    ("head2h.mcnemar_p",     "0.0006", "data/frontier/headtohead_metrics.v2final.json", "paired_diff_rad_dino_minus_resnet18.mcnemar_p", 4),
    # --- 预注册（第九节）---
    ("prereg.ours_auc",      "0.7616", "data/prereg/prereg_mol_metrics.json", "ours_shuffle.auc", 4),
    ("prereg.deepchem_auc",  "0.7099", "data/prereg/prereg_mol_metrics.json", "deepchem_order.auc", 4),
    ("prereg.diff",          "0.0517", "data/prereg/prereg_mol_metrics.json", "paired_diff.point", 4),
    ("prereg.eeg.A_acc",     "0.5086", "data/prereg/prereg_eeg_metrics.json", "arms.A_csp.acc", 4),
    ("prereg.eeg.B_acc",     "0.4494", "data/prereg/prereg_eeg_metrics.json", "arms.B_tangent.acc", 4),
    ("prereg.eeg.diff",      "-0.0593", "data/prereg/prereg_eeg_metrics.json", "paired_diff_B_minus_A.point", 4),
    # --- 第十三轮 conformal 边际覆盖（第十六节）---
    ("cf.raddino.thr",       "0.9167", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].imaging_raddino.thr.coverage", 4),
    ("cf.raddino.size",      "1.051",  "data/conformal/conformal_metrics.json", "arms[alpha_0.1].imaging_raddino.thr.mean_set_size", 3),
    ("cf.raddino.aps",       "0.9006", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].imaging_raddino.aps.coverage", 4),
    ("cf.resnet.thr",        "0.9167", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].imaging_resnet18.thr.coverage", 4),
    ("cf.dinov2.aps",        "0.9423", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].imaging_dinov2.aps.coverage", 4),
    ("cf.bbbp.aps",          "0.9141", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].mol_bbbp.aps.coverage", 4),
    ("cf.bace.thr",          "0.9007", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].mol_bace.thr.coverage", 4),
    ("cf.clintox.thr",       "0.8973", "data/conformal/conformal_metrics.json", "arms[alpha_0.1].mol_clintox.thr.coverage", 4),
    ("cf05.raddino",         "0.9551", "data/conformal/conformal_metrics.json", "arms[alpha_0.05].imaging_raddino.thr.coverage", 4),
    ("cf05.clintox",         "0.9452", "data/conformal/conformal_metrics.json", "arms[alpha_0.05].mol_clintox.aps.coverage", 4),
    # --- 第十四轮条件覆盖（第十七节）---
    ("cond.raddino.c0",      "0.7664", "data/conformal/conditional_metrics.json", "arms[alpha_0.1].imaging_raddino.thr.subgroups.class_0.coverage", 4),
    ("cond.raddino.c1",      "0.9951", "data/conformal/conditional_metrics.json", "arms[alpha_0.1].imaging_raddino.thr.subgroups.class_1.coverage", 4),
    ("cond.bbbp.c0",         "0.4857", "data/conformal/conditional_metrics.json", "arms[alpha_0.1].mol_bbbp.thr.subgroups.class_0.coverage", 4),
    ("cond.bace.c0",         "0.9394", "data/conformal/conditional_metrics.json", "arms[alpha_0.1].mol_bace.thr.subgroups.class_0.coverage", 4),
    ("cond.clintox.c1",      "0.0000", "data/conformal/conditional_metrics.json", "arms[alpha_0.1].mol_clintox.thr.subgroups.class_1.coverage", 4),
    ("cond05.clintox.c1",    "0.4545", "data/conformal/conditional_metrics.json", "arms[alpha_0.05].mol_clintox.thr.subgroups.class_1.coverage", 4),
    # --- 第十五轮分组校准（第十八节）---
    ("grp.clintox.pred.c1",  "0.0000", "data/conformal/grouped_metrics.json", "arms[alpha_0.1].mol_clintox.mondrian_pred.by_true_label.class_1.coverage", 4),
    ("grp.clintox.oracle.c1","0.7273", "data/conformal/grouped_metrics.json", "arms[alpha_0.1].mol_clintox.mondrian_true_oracle.by_true_label.class_1.coverage", 4),
    ("grp.bbbp.pred.c0",     "0.457",  "data/conformal/grouped_metrics.json", "arms[alpha_0.1].mol_bbbp.mondrian_pred.by_true_label.class_0.coverage", 3),
    # --- 第十六轮 ClinTox 模型层修复（第十九节）---
    ("rep.baseline.auc",     "0.7237", "data/clintox_repair_metrics.json", "arms.baseline.auc", 4),
    ("rep.balanced.auc",     "0.8184", "data/clintox_repair_metrics.json", "arms.balanced.auc", 4),
    ("rep.subs.auc",         "0.8230", "data/clintox_repair_metrics.json", "arms.balanced_subsample.auc", 4),
    ("rep.c1_80",            "0.0000", "data/clintox_repair_metrics.json", "conformal_80.by_true.class_1.coverage", 4),
    ("rep.c1_95",            "0.4545", "data/clintox_repair_metrics.json", "conformal_95.by_true.class_1.coverage", 4),
    # --- 第十七轮合法阈值（第二十节）---
    ("legal.auc",            "0.8384", "data/clintox_legal_threshold_metrics.json", "train_test_auc", 4),
    ("legal.cost.thr",       "0.300",  "data/clintox_legal_threshold_metrics.json", "arms.cost.threshold_calib_selected", 3),
    ("legal.cost.recall",    "0.364",  "data/clintox_legal_threshold_metrics.json", "arms.cost.test_diagnostic.hard_decision.recall", 3),
    ("legal.cost.mcc",       "0.312",  "data/clintox_legal_threshold_metrics.json", "arms.cost.test_diagnostic.hard_decision.mcc", 3),
    ("legal.prev.recall",    "0.909",  "data/clintox_legal_threshold_metrics.json", "arms.prevalence.test_diagnostic.hard_decision.recall", 3),
    # --- 第19轮集成（第二十二节）---
    ("ens.oracle",           "0.9423", "data/ensemble_metrics.json", "oracle_ceiling_ge1_correct", 4),
    ("ens.vote_acc",         "0.8862", "data/ensemble_metrics.json", "ensemble.majority_vote.acc", 4),
    ("ens.best_acc",         "0.8910", "data/ensemble_metrics.json", "ensemble_vs_best.best_acc", 4),
    ("ens.delta",            "-0.0048","data/ensemble_metrics.json", "ensemble_vs_best.delta_acc", 4),
    ("ens.mcnemar",          "1.0",    "data/ensemble_metrics.json", "ensemble_vs_best.mcnemar_p", 1),
    ("ens.decomp3",          "482",    "data/ensemble_metrics.json", "error_decomposition.3_correct", 0),
    # --- 第20轮回归 conformal（第二十三节）---
    ("reg.ridge.cov",        "0.8874", "data/conformal_regression_metrics.json", "arms.ridge[alpha_0.1].marginal_coverage", 4),
    ("reg.rf.cov",           "0.8675", "data/conformal_regression_metrics.json", "arms.rf[alpha_0.1].marginal_coverage", 4),
    ("reg.ridge.width",      "2.726",  "data/conformal_regression_metrics.json", "arms.ridge[alpha_0.1].mean_interval_width", 3),
    ("reg.ridge.red",        "0.490",  "data/conformal_regression_metrics.json", "arms.ridge[alpha_0.1].red_team.label_permuted_coverage", 3),
    # --- 第21轮 normalized 失败（第二十四节）---
    ("norm.rf.const",        "0.8675", "data/conformal_normalized_metrics.json", "arms.rf[alpha_0.1].constant_baseline.marginal_coverage", 4),
    ("norm.rf.norm",         "0.8477", "data/conformal_normalized_metrics.json", "arms.rf[alpha_0.1].normalized.marginal_coverage", 4),
    ("norm.ridge.bands_before", "0.900", "data/conformal_normalized_metrics.json", "arms.ridge[alpha_0.1].constant_baseline.by_band.band_0.coverage", 3),
    ("norm.ridge.bands_after",  "0.840", "data/conformal_normalized_metrics.json", "arms.ridge[alpha_0.1].normalized.by_band.band_0.coverage", 3),
    # --- 第22轮尺度扫描 + 选择效应（第二十五节）---
    ("scale.k10.cov",        "0.8940", "data/conformal_scales_metrics.json", "arms.ridge[alpha_0.1].knn_k10.marginal_coverage", 4),
    ("scale.k50.cov",        "0.9007", "data/conformal_scales_metrics.json", "arms.ridge[alpha_0.1].knn_k50.marginal_coverage", 4),
    ("scale.k50.band",       "0.8846", "data/conformal_scales_seed_stability.json", "seeds.42.min_band", 4),
    ("scale.seed_pass",      "3",      "data/conformal_scales_seed_stability.json", "n_pass", 0),
    ("scale.seed_total",     "6",      "data/conformal_scales_seed_stability.json", "n_seeds", 0),
    ("scale.seed_fail",      "3",      "data/conformal_scales_seed_stability.json", "n_fail", 0),
    # --- 第24-25轮新增口径 ---
    ("bin.raddino.ew15",     "0.1015", "data/ece_bin_sensitivity.json", "schemes.ew15.ece.raddino", 4),
    ("bin.delta.rad_dinov2", "-0.0167","data/ece_bin_sensitivity.json", "bootstrap_ci_ew15.raddino_minus_dinov2.point", 4),
    ("xd.bbbp.ew15",         "0.0409", "data/ece_crossdomain.json", "schemes.ew15.ece.bbbp", 4),
    ("xd.csp.ew15",          "0.1555", "data/ece_crossdomain.json", "schemes.ew15.ece.eeg_csp", 4),
    ("xd.tangent.ew15",      "0.0971", "data/ece_crossdomain.json", "schemes.ew15.ece.eeg_tangent", 4),
    ("ens.oracle",           "0.9423", "data/ensemble_metrics.json", "oracle_ceiling_ge1_correct", 4),
    ("ens.three_correct",    "482",    "data/ensemble_metrics.json", "error_decomposition.3_correct", 0),
    ("ens.delta",            "-0.0048","data/ensemble_metrics.json", "ensemble_vs_best.delta_acc", 4),
]


NARRATIVE_RULES = [
    # id, 当前证据要求（必须全部出现）, 旧口径残留（任一出现即失败）
    ("gap_attribution", ("组合累计降幅为 **0.2366**", "97.5% 是单切 split 的未配对观察比值"), ("单因素切到 DeepChem 精确 split 一项就消掉", "切分实现能解释 97.5%")),
    ("fusion_scope", ("融合特征并非普适最优", "ClinTox 上还显著劣于 MACCS"), ("融合特征在严格 scaffold split 下没有掉",)),
    ("eeg_cross_subject", ("稳健优势未成立", "冻成单次 fit 的预注册协议两臂均无优势证据"), ("跨被试结论一直是",)),
    ("eeg_null_partial", ("完整 100 元素数组", "未伪造未打印的值"), ("negative_eeg_metrics.json | null 分布全量数组",)),
    ("no_pending_markers", (), ("含待落盘行", "置换进行中", "重跑落盘中")),
    ("scope_five_directions", ("五个方向",), ("六个方向所有",)),
    # --- 第13-17轮新增口径 ---
    ("conformal_marginal", ("12/12 arm", "可交换性"), ("边际覆盖没有达标",)),
    ("conditional_collapse", ("边际 12/12 达标", "条件覆盖大面积塌陷"), ("条件覆盖同样达标", "子群覆盖全部达标")),
    ("grouped_repair_boundary", ("预测分组修不动 ClinTox",), ("分组校准彻底修复", "分组校准修复了 ClinTox")),
    ("clintox_unusable", ("不可用端点",), ("ClinTox 已可用", "ClinTox 可作为可靠端点")),
    ("legal_threshold_blind", ("test 偷看", "盲评"), ("阈值 0.20 是合法选择",)),
    # --- 第19-22轮新增口径 ---
    ("ensemble_no_gain", ("互补不等于增益", "集成未超最强单模型"), ("集成显著提升", "集成增益稳定")),
    ("regression_conformal", ("回归 Conformal", "等宽区间"), ("回归也有覆盖保证的类别集合",)),
    ("normalized_failure", ("修复尝试失败", "Normalized conformal 在真实 BACE 上没有修复条件覆盖"), ("normalized 修复了条件覆盖",)),
    ("selection_effect", ("选择效应", "3/6 PASS"), ("winner 稳定有效", "k=50 是稳健最优")),
    # --- 第24-25轮新增口径 ---
    ("ece_bin_stable", ("六种 bin 方案", "排序完全一致"), ("排序随 bin 数翻转",)),
    ("eeg_caliber_protocol", ("协议依赖", "黎曼 TangentSpace+LR 只要 0.0971"), ("EEG 校准差是数据属性",)),
]


def get_path(obj: dict, dotted: str):
    """Traverse dotted paths; a segment with a dot in the KEY uses [key.with.dot] syntax."""
    cur = obj
    for plain, bracket in re.findall(r"([^.\[\]]+)|\[([^\]]+)\]", dotted):
        cur = cur[plain if plain else bracket]
    return cur


def audit_narrative(report: str) -> list[dict]:
    """检查历史轮次的旧口径是否在报告里留成当前结论。"""
    rows = []
    for rid, require, forbid in NARRATIVE_RULES:
        missing = [s for s in require if s not in report]
        stale = [s for s in forbid if s in report]
        ok = not missing and not stale
        rows.append({"rule": rid, "required_missing": missing,
                     "forbidden_present": stale, "pass": ok})
    return rows


def selftest() -> None:
    assert get_path({"a": {"b": 1.23456}}, "a.b") == 1.23456
    assert get_path({"a": {"alpha_0.1": {"c": 7}}}, "a[alpha_0.1].c") == 7
    assert get_path({"arms": {"alpha_0.05": {"x": 2}}}, "arms[alpha_0.05].x") == 2
    assert round(1.23456, 4) == 1.2346
    assert f"{1.1995433:.2f}" == "1.20"
    assert f"{2873:.0f}" == "2873"
    assert "-0.0593" in "diff -0.0593 CI"
    assert "\u22120.0593".replace("\u2212", "-") == "-0.0593"
    ok_text = ("组合累计降幅为 **0.2366**；97.5% 是单切 split 的未配对观察比值；融合特征并非普适最优；ClinTox 上还显著劣于 MACCS；稳健优势未成立；冻成单次 fit 的预注册协议两臂均无优势证据；完整 100 元素数组；未伪造未打印的值；五个方向；12/12 arm；可交换性；边际 12/12 达标，条件覆盖大面积塌陷；预测分组修不动 ClinTox；不可用端点；test 偷看拿掉后做盲评；互补不等于增益；集成未超最强单模型；回归 Conformal；等宽区间；修复尝试失败；Normalized conformal 在真实 BACE 上没有修复条件覆盖；选择效应；3/6 PASS；六种 bin 方案下排序完全一致；EEG 校准差是协议依赖，黎曼 TangentSpace+LR 只要 0.0971")
    assert all(r["pass"] for r in audit_narrative(ok_text))
    for bad in ("单因素切到 DeepChem 精确 split 一项就消掉", "切分实现能解释 97.5%", "融合特征在严格 scaffold split 下没有掉", "跨被试结论一直是", "含待落盘行", "六个方向所有", "边际覆盖没有达标", "条件覆盖同样达标", "分组校准彻底修复", "ClinTox 已可用", "阈值 0.20 是合法选择", "集成显著提升", "集成增益稳定", "回归也有覆盖保证的类别集合", "normalized 修复了条件覆盖", "winner 稳定有效", "k=50 是稳健最优"):
        assert not all(r["pass"] for r in audit_narrative(ok_text + "；" + bad)), bad
    print("SELFTEST PASS: path traversal / bracket keys / rounding / format widths / minus-sign normalization / narrative rules red+green (15 rules)")


def main() -> None:
    report = REPORT.read_text(encoding="utf-8")
    cache: dict[str, dict] = {}
    rows = []
    num_failures = []
    for cid, shown, rel, dotted, ndigits in CLAIMS:
        if rel not in cache:
            cache[rel] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        raw = get_path(cache[rel], dotted)
        if ndigits == 0:
            rendered = f"{raw:.0f}"
        else:
            rendered = f"{raw:.{ndigits}f}"
        # 报告排版用 Unicode 减号 U+2212，JSON/格式化用 ASCII '-'：比较前统一归一化
        def norm(s: str) -> str:
            return s.replace("\u2212", "-").replace("\u2013", "-")
        value_ok = norm(rendered) == norm(shown)
        # 报告里匹配时同时接受两种减号写法
        in_report = (shown in report) or (norm(shown) in norm(report))
        ok = value_ok and in_report
        rows.append({"claim": cid, "report_shown": shown, "json_value": raw,
                     "rendered": rendered, "source": f"{rel}:{dotted}",
                     "value_matches": value_ok, "in_report": in_report, "pass": ok})
        if not ok:
            num_failures.append(cid)

    narrative = audit_narrative(report)
    narrative_failures = [r["rule"] for r in narrative if not r["pass"]]
    failures = num_failures + narrative_failures

    payload = {
        "experiment": "Round 11+12: evidence-chain and narrative-coherence audit of BME-DEEP-DIVE.md",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "report": str(REPORT.relative_to(ROOT)),
        "n_claims": len(rows),
        "n_claims_pass": sum(r["pass"] for r in rows),
        "n_narrative_rules": len(narrative),
        "n_narrative_pass": sum(r["pass"] for r in narrative),
        "n_pass": len(rows) + len(narrative) - len(failures),
        "n_fail": len(failures),
        "failures": failures,
        "method": "each claim's report string must equal its JSON value rendered at "
                  "the report's precision AND appear verbatim in the report; "
                  "no fuzzy matching",
        "claims": rows,
        "narrative_rules": narrative,
        "verdict": "PASS" if not failures else "DRIFT_DETECTED",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {OUT.relative_to(ROOT)}")
    print(f"claims={len(rows)} pass={payload['n_claims_pass']} "
          f"narrative={len(narrative)} pass={payload['n_narrative_pass']} "
          f"total_fail={payload['n_fail']} verdict={payload['verdict']}")
    for r in rows:
        if not r["pass"]:
            print(f"  FAIL {r['claim']}: shown={r['report_shown']} "
                  f"json={r['json_value']} rendered={r['rendered']} "
                  f"in_report={r['in_report']} src={r['source']}")
    for r in narrative:
        if not r["pass"]:
            print(f"  FAIL {r['rule']}: missing={r['required_missing']} "
                  f"stale={r['forbidden_present']}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        main()
