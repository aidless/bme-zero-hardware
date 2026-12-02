# BME 深挖作品集 · 封版清单（29 轮）

> 仓库：https://github.com/aidless/bme-zero-hardware （PUBLIC）
> 主报告：BME-DEEP-DIVE.md（1401 行，31 节）
> 封版日期：2026-12-02
> 证据闸：92 条数字绑定 + 17 条叙事规则，total_fail=0
> 零上下文复核：4 次（第 12/18/23/26 轮），累计 14 条 mismatch 全为范围/方向/口径词，核心结论零推翻

---

## 一、五方向最终口径（可写进简历的版本）

| 方向 | 早期数字 | 最终诚实口径 | 关键限制 |
|---|---|---|---|
| ① 影像 | ResNet18 AUC 0.9741 | 0.9721 [0.957, 0.983]，迁移学习；Rad-DINO 冻结 CLS probe 0.9735 [0.963,0.983]，同协议优于 ResNet18 0.9242（Δ+0.0493 [0.0305,0.0699]） | 无官方榜单；同架构消融拆出纯预训练域 +0.0224 [0.0083,0.037]、架构/监督残余 +0.0269； McNemar p=0.103 阈值不显著 |
| ⑤ 制药 | 融合 AUC 0.9405 | BBBP scaffold 0.9413 [0.904,0.972]；BACE scaffold 0.8998；ClinTox **不可用端点** | 融合非普适最优（ClinTox 显著劣于 MACCS −0.0901 [−0.151,−0.035]）；0.23 gap 是 6 因素组合效应非单一 split |
| ⑥ 单细胞 | 126 对显著通讯 | 630 检验 BH-FDR q<0.05 得 **83 对**（置换负对照 q<0.05 为 0）；res=0.5/0.7/1.0 → 7/8/10 群，ARI 0.588/0.631/1.0 | 跨组织 heart_1k_v3 是 mm10 小鼠心脏，8/8 人类 marker 不匹配；marker/通讯只在组织+物种+批次+分辨率内成立 |
| ② 细胞图像 | 230 核 | DSB2018 GT Dice：传统 0.7765 [0.745,0.805]、adapt 0.8041、Cellpose3 0.8547 [0.816,0.885] | 2D 核分割 Dice ≠ 3D 类器官质量；无湿实验验证生物学功能 |
| ③ EEG | CSP test acc 0.7778 | 被试内 0.76±0.05；CSP 跨被试塌到 0.4944 [0.422,0.567]（CI 跨 0.5）；黎曼 ensemble 0.5802 [0.533,0.627] 但预注册单次 fit 两臂均无优势 | 校准依赖协议：CSP ECE 0.1555 vs 黎曼 0.0971（ew15）；0.7778 是被试特异，不可外推 |

---

## 二、29 轮增量（按方法学主题）

| 轮次 | 新增量 | 结论方向 |
|---|---|---|
| 1–3 | 22 方向盘点、零硬件筛选、五方向实测基线 | 5 条可计算路径落地 |
| 4–6 | 文献逐条验号、bootstrap CI、scaffold split、BH-FDR | 6 个数字无一可直接写"超 SOTA"；证伪 9 个文献 id |
| 7–11 | 类器官/EEG 审稿级、跨数据集、跨被试、校准、21 项清单、预注册 | 泛化依赖协议；预注册推翻黎曼事后 ensemble 优势 |
| 12 | 零上下文复核（首轮） | 4 类硬伤：gap 归因、head-to-head 变量、ClinTox verdict、scaler 泄漏 |
| 13–17 | Conformal 四步曲 + ClinTox 合法阈值 | 边际 12/12 PASS → 条件覆盖 4/6 FAIL → 分组修复分两层 → 模型层 AUC 可修覆盖不可修 → 合法阈值仍不可用 |
| 18 | 零上下文复核（第 2 次） | 4 条 mismatch 全为口径瑕疵，核心不变 |
| 19–25 | 集成错误分解、回归/normalized conformal、尺度选择效应、ECE bin 敏感性、跨方向 ECE | 互补≠增益；normalized 修复失败；winner 是选择效应；校准排序跨 bin 稳但协议依赖 |
| 26 | 零上下文复核（第 3 次）+ 闸扩 92/17 | 3 条 mismatch（范围/方向/过宽），核心不变 |
| 27 | 细胞通讯 BH-FDR + 置换负对照 | 126（未校正）与 83（BH-FDR）口径统一，负对照干净 |
| 28 | 封版前过时陈述清理 | 日期行 + "无金标准" + 总表三处过时已修；章节编号错位已修 |
| 29 | 封版清单计数实测复算 | JSON 36→40、图 29→28、预注册路径改根目录；补同步 bench_frontier_headtohead.py |

---

## 三、可复算产物清单

- 脚本：52 个作品集相关（bench_* 41 + mini_project* 6 + adv_* 4 + build_portfolio.py 1）；仓库 /tmp/bme-zero-hardware 实际 55 个 .py 含 3 个辅助脚本
- 指标 JSON：40 个（`data/**` 中含 metric/sensitivity/audit/result 的文件；`data/**` 全部 JSON 共 232 个，含缓存与中间产物）
- 图：28 张 PNG（`figures/`）
- 预注册：2 份冻结 sha256（`PREREGISTRATION-1-EEG-crosssubject.md`、`PREREGISTRATION-2-Mol-split-effect.md`，仓库根目录），冻结记录 `data/prereg/FREEZE.log`
- 文献核实 notes：`notes/2026-11-2*.md`
- 零上下文审计：`data/claim_audit_round18.json`、`data/claim_audit_round26.json`
- 证据闸：`bench_evidence_audit.py`（92/17 + 红绿 selftest）

复现命令（节选）：
```bash
python3 bench_evidence_audit.py            # 92/92 + 17/17，total_fail=0
python3 bench_frontier_ablation.py         # 三臂 AUC 分解
python3 bench_mol_rigorous_v2.py           # BBBP scaffold split + bootstrap
python3 bench_scrna_comm_rigorous.py       # 通讯 BH-FDR + 置换负对照
python3 bench_conformal.py                 # 边际覆盖
python3 bench_conformal_conditional.py     # 条件覆盖塌陷
```

---

## 四、已知边界（写进作品集时不可省）

1. 全部数字来自本机 RTX 3060 6GB、Python 3.12、torch 2.14.1+cu130、scanpy 1.12.6、rdkit 2026.09.1、mne 1.13.2；pip 装包需 `--break-system-packages`。
2. 无官方 SOTA 榜单的端点（PneumoniaMNIST、BBBP/PneumoniaMNIST 官方）只做同口径内部对照，不写"超过 SOTA"。
3. 零上下文复核 4 次累计 14 条 mismatch 全是范围/方向/口径词——含"全部/都/比…更/随…上升"必须回 JSON 复算。
4. ClinTox 在阴性对照、conformal 覆盖、合法阈值三条独立路径均不达标，定稿为**不可用端点**。
5. 2D 核分割 Dice 不外推到 3D 类器官；小鼠心脏数据不外推到人 PBMC。
6. 全部公开数据（EEGBCI、10x PBMC3k、BBBP/BACE/ClinTox、medmnist、DSB2018），无隐私数据；`FETCH_DATA.md` 给下载命令和 sha256。

---

## 五、封版判据（本次实测）

| 判据 | 结果 |
|---|---|
| 报告行数 / 章节 | 1401 行 / 31 节，无重复编号 |
| Markdown 格式（fence/表格/表前空行） | 0 问题 |
| 证据闸 | 92/92 数字 + 17/17 叙事，total_fail=0 |
| GitHub HEAD | local = remote = 6175800（封版后新 commit 见下） |
| 密钥扫描 | 0 命中 |
| 过时陈述 | 日期行、"无金标准"、总表、章节编号四处已修 |
