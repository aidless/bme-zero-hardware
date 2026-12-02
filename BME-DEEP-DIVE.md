# 生物医学工程深挖报告 · 从入门基线到审稿级 benchmark

> 目的：把已开源作品集（github.com/aidless/bme-zero-hardware）的五个方向从"单数字 demo"升级到"经得起审稿的 benchmark"。核心动作有两层：① 联网逐条核实 2024–2026 真实前沿（号-题一致 + 数字溯源，杜绝编造 DOI）；② 用更严格的实验协议重估我们的基线，并诚实标注口径差异。
>
> 日期：2026-11-24（第三轮补齐类器官 & EEG；第四轮跨数据集、跨被试与概率校准）→ 2026-11-26（第五轮 21 项清单逐条做完；第六轮预注册与分析者自由度；第七—八轮前沿基础模型与同架构消融；第九—十一轮阴性对照、功效边界与证据链审计）→ 2026-12-02（第十二—十八轮零上下文复核、conformal 四步曲、ClinTox 合法阈值；第十九—二十七轮集成错误分解、回归/normalized conformal、ECE bin 敏感性、跨方向校准与细胞通讯 BH-FDR） · 证据分级：🟢 已打开正文核对标题/年份/数字 ｜ 🟡 仅搜索摘要未验证（不得当事实）｜ ⚪ 自报未独立复现

---

## 零、一句话结论

深挖之后，**我们作品集最初的六个数字没有一个能直接写成"超过 SOTA"**——不是因为结果差，而是因为 SOTA 对比必须口径一致（切分方式、预训练与否、特征维度、是否去重、被试内还是跨被试）。本报告的真正产出是：把每个数字放回它真实的口径里，并给出审稿人会问的 bootstrap 置信区间、scaffold split、seed 稳定性、多重检验校正、阴性对照与功效边界。后续严格验证同时收紧了两个早期乐观说法：**融合特征并非普适最优**——在 BBBP/BACE 上相对单 ECFP4 的正增量不显著，ClinTox 上还显著劣于 MACCS；**EEG 的 0.7778 是被试内结果**——多 seed 为 0.76±0.05，扩到 9 人后跨被试表现依赖模型与预测规则，冻成单次 fit 的预注册协议两臂均无优势证据。文献核实覆盖全部五个方向，并对不存在官方榜单的方向如实留白。

**第四轮的新发现更尖锐**：三个方向的"外部验证 / 校准"把前面的乐观进一步收敛。① 制药换到第二个数据集 BACE，融合特征相对单 ECFP4 仍是正增量，但 bootstrap CI 跨 0、统计上不显著——"融合永远最优"不成立；② 影像换到 7 类 DermaMNIST，协议可迁移（macro-AUC 0.9343），但与二分类不同口径；③ EEG 的 **CSP+LR** 换被试后从被试内 0.76 塌到近随机（LOSO pooled acc 0.4944，CI 覆盖 0.5），说明 **S001 的高分不能直接外推到其他被试**；后续黎曼 ensemble 协议出现弱证据，但第六轮单次 fit 预注册又让优势消失，因此最终结论是"泛化依赖协议，稳健优势未成立"；④ 概率校准上 BBBP 可信（ECE 0.041），EEG 被试内 OOF 严重失校准（ECE 0.152）。一句话：**判别力、泛化力、概率可信是三件事，单数据集单被试的单数字三样都没证明。**

---

## 一、AI 医学影像：0.9741 不能写"超过 SOTA"

### 1.1 前沿核实（🟢 已核对正文）

| 工作 | 出处（已验号） | 核心数字 |
|---|---|---|
| **PanDerm** | Nature Medicine 2025, 31:2691–2702；arXiv:2410.15038；DOI 10.1039→见 nature.com/articles/s41591-025-03747-y | 2.1M 图/11 机构/4 成像模态；28 项 benchmark 全 SOTA；仅用常规标注量的 5–10%；读者研究早黑检出 +10.2%、皮肤癌诊断 +11%、128 种病鉴别 +16.5% |
| Rad-DINO | arXiv:2401.10815（注意论文标题里**没有** "Rad-DINO" 字样） | 纯图像自监督胸片编码器，论证不需文本监督即可达/超语言监督模型；摘要无具体 AUC |
| MedImageInsight | arXiv:2410.06542（2024-10） | 跨 9 类影像的嵌入模型；多数领域 AUC>0.9；骨龄达专家水平 |
| CheXzero | Nature BME 2022, 6:1399–1406 | 无显式标注胸片自监督；8 种病理中 3 种超全监督模型 |
| ELIXR | arXiv:2308.01317 | zero-shot mean AUC 0.850（13 findings）；1%/10% 数据 0.893/0.898 |
| EVA-X | npj Digital Medicine 2025-11, 8:678 | 20+ 病理、11+ 检测任务领先 |
| MedGemma | arXiv:2507.05201（含 MedSigLIP 编码器） | 医学多模态 QA +2.6–10%；胸片 finding 分类 +15.5–18.1% |

**术语纠正**：PanDerm 是"多**成像模态**视觉基础模型"（皮肤镜/临床照/皮肤病理/全身照），不是图文对话式多模态大模型——这是之前调研里被写错的地方。

### 1.2 SOTA 对比的口径陷阱

PneumoniaMNIST 没有官方 leaderboard（Papers with Code 已停服），能核到的公开数字来自第三方站 sota2.com：**ResNet-18 从头训练 ERM，test AUC 0.9556**。

我们的 **0.9741 是 ImageNet 预训练 ResNet18 迁移学习**——用了预训练权重，与从头训练口径不同，**不能相减声称超过 SOTA**。稳妥表述："迁移学习 test AUC 0.97 量级，与公开从头训练基线（≈0.956）同区间；二者协议不同，不做直接比较。"

### 1.3 我们重估的实测（新增实验 `bench_imaging_rigorous.py`）

同一 ResNet18 迁移学习协议重跑，加 1000× bootstrap：

```
[test] acc=0.8558 auc=0.9721 f1=0.8963
[test AUC 95% CI] 0.9721 [0.9569, 0.9833]  (bootstrap n=1000)
```

关键发现：上次跑 0.9741、这次 0.9721，**GPU 训练有 seed 抖动**。报告数字应写区间 0.957–0.983，而非小数点后四位的单值——这正是单数字 demo 最容易被审稿人挑刺的地方。

---

## 二、AI 制药：0.9405 在 random split 下成立，但不能对标 MoleculeNet

### 2.1 前沿核实（🟢 已核对正文）

- **MoleculeNet**（BBBP 权威出处）：arXiv:1703.00564v3，Chemical Science 2018, 9, 513–530，DOI 10.1039/C7SC02664A。原文 §3.1.12 明确写"Scaffold splitting is also recommended for this well-defined target"。§3.2/§4.1 论证 scaffold split 比 random split 更能测泛化。
- **MoleculeNet Table 6（scaffold split）BBBP**：RF 0.714 / KernelSVM 0.729 / GraphConv 0.690 / Weave 0.671。
- **DeepChem 官方 leaderboard（scaffold split）**：ECFP4+RF 0.7194±0.0068 / GCN 0.6760±0.0195。
- **Chemprop / D-MPNN**（arXiv:1904.01561）：同是 scaffold split 但不同实现，BBBP ensemble 达 0.925±0.036——说明"scaffold split"不是一个数，seed/数据处理/特征都会大幅影响。
- **基础模型年份纠正**：ChemBERTa-2 (2022)、MolCLR (2021)、GROVER (2020)、Uni-Mol (ICLR 2023) 都不是 2024–2026。真正核到的 2025 代表是 **Token-Mol 1.0**（Nature Communications 2025, 16:4416，token-only 3D 药物设计，比扩散模型快 35 倍）。
- Un-Mol "14/15 SOTA"、Token-Mol 的 +30%/35× 均为**作者自报摘要**，标注后方可引用。

### 2.2 我们自己发现的两个协议错误（这是深挖最有价值的部分）

复查 `data/BBBP.csv` 发现：
1. **2050 行里只有 1986 个唯一 canonical SMILES**，64 个是同一分子的不同写法——random split 下这些同分子会同时落入训练/测试，造成身份泄漏。
2. 我第一版 scaffold split（`bench_mol_rigorous.py`）按骨架簇大小升序切分、不分层，导致 test 正类率 0.668 vs train 0.788 的分布漂移，且不符合 DeepChem `ScaffoldSplitter` 算法——**不可复现的自定义口径**。

### 2.3 v2 修正实验（`bench_mol_rigorous_v2.py`，已实测）

按 RDKit canonical SMILES 去重（2050→1975 有效唯分子，75 丢弃），用 DeepChem 标准 scaffold split（骨架组按大小降序填 train/valid/test），验证 train/test 骨架重叠=0：

```
                        RANDOM split          SCAFFOLD split (DeepChem)
ECFP4-1024             AUC=0.9078             AUC=0.8961
ECFP4-2048             AUC=0.9122             AUC=0.9100
ECFP4-2048+desc        AUC=0.9172             AUC=0.9385
ECFP4+MACCS+desc       AUC=0.9288 [0.895,0.956]  AUC=0.9413 [0.904,0.972]
best random-vs-scaffold inflation: -0.0125 AUC  (scaffold 反而更高)
5-seed scaffold 稳定性 (v1 口径): mean=0.9364 std=0.0015

作品集原始口径（`adv_mol.py`，random split 1500/550、RF500，未去重未 scaffold）对照，
用于说明"同一份数据换 split 协议，数字完全不同"：ECFP4-2048 AUC=0.9182；MACCS-167 AUC=0.9352；
ECFP4+desc AUC=0.9283；ECFP4+MACCS+desc（2223 维）AUC=0.9405。上表 v2 严格口径下同样四组为
0.9100 / 见 §2.3 / 0.9385 / 0.9413——**random 与 scaffold 不可混写，且 0.9405 与 0.9413 是两个协议下的两个数**。
```

诚实结论：
- 去重 + 严格 scaffold split 后，融合表征 **AUC 0.9413 没有掉、反而略升**——说明原始 0.9405 不是靠同骨架泄漏堆出来的，融合特征有真实泛化能力。
- 但 **0.94 vs MoleculeNet 官方 0.71 的 0.23 差距必须作为开放问题写明**，不能假装解决。来源至少有三：特征维度（2223 vs 1024）、集成规模（500 树）、split 实现差异（MoleculeNet/Chemprop 自己也相差 0.21）。这也说明"BBBP SOTA"没有单一可信数字，引用时必须连同 split 与实现一起写。
- 正确表述："在 canonical 去重 + DeepChem scaffold split 下，ECFP4+MACCS+描述子 RF 的 test AUC=0.9413 [0.904,0.972]；该数字高于 MoleculeNet 2018 用 1024-bit 浅层模型的 0.714，两者特征/模型/实现均不同，仅作定性参考，不声称 SOTA。"

---

## 三、单细胞组学：聚类稳不稳、126 对显著经不经得起多重检验

### 3.1 前沿核实（🟢 已核对期刊 abs 页；两个高危 arXiv id 被证伪）

**重要纠错**：凭记忆常写的 scGPT=arXiv:2304.05360、scBERT=arXiv:2207.09583 **号题不符**（前者实为信息论论文，后者实为统计物理论文）——一律改用期刊 DOI + 卷页引用。

| 模型 | 出处（已验号） | 规模/数字 |
|---|---|---|
| scGPT | Nature Methods 2024, DOI 10.1038/s41592-024-02201-0 | >33M 细胞；含扰动响应预测、基因网络推断 |
| Geneformer | Nature 2023, 618:616–624, DOI 10.1038/s41586-023-06139-9 | ~30M 细胞 |
| scFoundation | Nature Methods 2024, 21:1481–1491, DOI 10.1038/s41592-024-02305-7 | 100M 参数、~20000 基因、>50M 细胞 |
| UCE | Nature 2026, 656:183–191, DOI 10.1038/s41586-026-10689-z | 36M 细胞、>1000 细胞类型、8 物种；zero-shot 无需微调 |
| scBERT | Nature Mach Intell 2022, 4:852–866, DOI 10.1038/s42256-022-00534-z | 注意 2024-12 有 Matters Arising（DOI 10.1038/s42256-024-00949-w） |

细胞通讯工具链：CellChat v2（Nature Protocols 2024, DOI 10.1038/s41596-024-01045-4）、CellPhoneDB v2.0（Nature Protocols 2020, 15:1484–1506）、LIANA+（Nature Cell Biology 2024, 26:1613–1622，同时支持单细胞+空间转录组）、NicheNet（Nature Methods 2019）。Dimitrov et al. 2022 benchmark（Nature Communications, DOI 10.1038/s41467-022-30755-0）指出"方法间资源重叠有限、有先验偏倚"——具体百分比未取到正文，不引用数值。

PBMC3k 官方范式核对：Scanpy 教程 resolution=0.7→8 群；Seurat 教程 resolution=0.5→9 群。**我们的 resolution=1.0 是社区常用值，不是官方默认**——报告里要明确声明这一点。

2025–2026 新方向：AI 虚拟细胞 / 扰动预测（State，bioRxiv DOI 10.1101/2025.06.26.661135，>100M 扰动细胞训练，Cell-Eval 框架；⚠️ 上游摘要有 "contexts" 文本污染，标题以 bioRxiv 原文为准）。

### 3.2 我们重估的实测（新增实验 `bench_scrna_rigorous.py`，已实测）

审稿人会问的两件事——聚类稳不稳、多重检验校正没有：

```
[clustering stability] ARI vs baseline leiden (res=1.0):
  res=0.6 mean=0.628 | res=0.8 mean=0.667 | res=1.0 mean=0.932 | res=1.2 mean=0.880
[multiple testing] 630 sender-receiver-LR tests:
  p<0.05 (uncorrected): 126 significant
  BH-FDR q<0.05:        83 significant
  expected false positives at p<0.05 under global null: 32
  top FDR survivor: B->cycling CD74-MIF score=6.090 p=0.000 q=0.000
```

诚实结论：
- **聚类在 res=1.0 附近稳定**（跨 seed 平均 ARI 0.932），但降到 res=0.6/0.8 时 ARI 只有 0.63/0.67——细胞数/分辨率变化会明显改变分组，**必须显式声明 resolution**。
- 原来的 126 对显著是 630 次检验未校正的结果，全局零假设下期望 32 个假阳性。**本次审稿级重估中 BH-FDR 校正后剩 83 对**，最强的 B↔cycling CD74-MIF（score 6.090） survived（q<0.001）——核心生物学结论成立；这是第二轮 res=1.0 的分析口径，后面第八轮 `bench_scrna_resolution.py` 从 `.h5ad` kNN 重跑得到 194 对，二者检验底物不同，报告以各自脚本原文为准，不混成一个数。
- 修脚本时抓到一个真 bug：BH 校正把 q 值写到排序后位置却按原始索引读取，出现 p=0.836 却 q=0.000 的荒谬行；改成按原始索引写回后结果才可信（呼应 AGENTS.md 第 8 条"门必须能失败"）。

## 四、类器官 & EEG（第三轮补齐前沿核实 + 审稿级重估）

> 前两轮这一节只写了"沿用旧结论"。第三轮把这两个方向也拉到与影像/制药/单细胞同一审稿标准：每个方向新增一个审稿级脚本，数字全部本机实测。

### 4.1 类器官：前沿核实 + 细胞图像分割 230 核稳不稳

**前沿核实（🟢 本轮新增 6 条，全部 web_fetch 验号、出版社/abs 页 + Crossref/NCBI 双源）**

| 文献 | 核心贡献与关键数字 |
|---|---|
| Nature 644:1010-1019 (2025) "Morphodynamics of human early brain organoid development"，Jain/Treutlein (ETH)，DOI 10.1038/s41586-025-09151-3 | 活体光片追踪脑类器官形态动力学：day0~500 iPSC、16 个并行成像、188h/30min；体积 4×；管腔数 day5→6 由 3.7±2.5→13.4±2.5 后融合降至 5.4；无基质峰值 day7.8 vs Matrigel day5.3 |
| Nat Rev Bioeng 2:588-608 (2024) "Integrating organoids and organ-on-a-chip devices"，Zhao/Radisic，DOI 10.1038/s44222-024-00207-z | 器官芯片综述（9 类器官），点名血管化/批次/验证三瓶颈 |
| Nat Commun 17:7096 (2026) 腔室样心脏类器官，Zou/Pei，DOI 10.1038/s41467-026-73822-6 | day11.5 成腔、>day90.5 稳定、成功率 95%(N=8,n>600)；心肌细胞 87.4%、~60 BPM、APD50 88.57±25.65 ms |
| npj Precis Oncol 10:228 (2026) GBM 类器官自动药筛，Jungwirth/Herold-Mende，DOI 10.1038/s41698-026-01552-5 | 11 患者/166 药/924 类器官、术后 8 天出结果；仅 0.048%(8/166) 药使活性≤50%；romidepsin IC50<3 nM；marizomib >100× 弱，复现 EORTC-1709 三期失败 |
| arXiv:2609.08696 "MorphoOrgaAgent"（MICCAI 2026 workshop） | 基础模型多智能体类器官分析：Cellpose+SAM3 零样本分割 + MorphoOrgaVQA 基准 |
| FDA 监管 (2025-04-10 / 2026-04-20) | 明确类器官/器官芯片+AI 毒理替代动物实验（IND 即实施）；一年进展：>90% 药过动物实验却未获批、鲎检测年免>100万动物、首个 AI 药研工具获批 |

**证伪/易记错 id**：MorphoOrgaAgent 正确号 arXiv:2609.08696，易错近似号 2609.08669 / 2509.08696 / 2609.08966 均错；"肠类器官纳入 FDA NAMs"检索命中 PMID 42687608 实为另一题名（Advances in NAMs at FDA... CPT 2026），已剔除避免张冠李戴。**留白**：无官方类器官 SOTA 榜单，"心脏/肿瘤 SOTA"仅为代表性里程碑标签，不写排名分数；FDA 一手 PDF (HTTP 402) 与 PMC 全文 (reCAPTCHA) 未直取，结论只引官方新闻稿+NCBI 元数据。

**分割重估（`bench_organoid_rigorous.py`，已实测）**

**诚实边界先行**：`skimage.data.human_mitosis()` 是 HeLa 单层细胞核的 2D 荧光图，**不是 3D 类器官**；第三轮时无人工分割金标准，算不出 Dice/IoU。**第五轮补做了 DSB2018 公开金标准（32 图）：传统流水线 Dice 0.7765 [0.745,0.805]、adapt 0.8041、Cellpose3 0.8547 [0.816,0.885]**——但这是 2D 细胞核分割的 Dice，仍不等于 3D 类器官质量。纯计算能做的是"已有显微图的自动分割与形态定量"，不能培养类器官、不能验证生物学功能。

三个审稿人会问的问题，逐一实测：

| 检验 | 结果 | 判断 |
|---|---|---|
| 参数敏感性网格（sigma 1.5–3.0 × min_dist 8–12 × peak_thr 2–4，共 36 组） | 核计数 225.8±16.9，范围 [197, 252]，**CV=0.075**；面积均值 155.5±21.8 | 计数对参数不算敏感（CV 7.5%），baseline(2.0,10,3.0)=230 落在均值附近 ✅ |
| bootstrap CI（2000 次重采样，baseline 形态） | 面积 142.7 [134.1, 153.0]；直径 13.15 [12.79, 13.55]；圆度 0.971 [0.954, 0.987]；离心率 0.574 [0.554, 0.595] | 区间窄、点估计稳 ✅ |
| 加噪鲁棒性（高斯噪声 σ=0–0.15，每档 5 次） | 计数保持率 1.000 → 0.988 → 0.943 → 0.876 → 0.826 | σ≤0.05 保持 >94%，σ=0.15 掉到 82.6% —— 强噪声下会漏检，如实标注 ⚠️ |

产物：`figures/organoid_sensitivity_heatmap.png`、`data/organoid/organoid_rigorous_metrics.json`。

### 4.2 EEG 解码：0.7778 放进什么口径

**前沿核实（🟢 本轮新增 8 条，全部 web_fetch 实页号-题一致验号）**

| 文献 | 核实结论与关键数字 |
|---|---|
| LaBraM — arXiv:2405.18765 (ICLR 2024) | ~2500h/~20 数据集预训练；**摘要无 MI 任务，不能称「MI SOTA」** |
| BrainGPT（原 EEGPT，Yue 等）— arXiv:2410.19779 | v1 2024 名 EEGPT，v2 2025-08 改名 BrainGPT；37.5M 样本、最高 1.1B 参数、5 任务 12 benchmark 超 specialist |
| EEGPT（Wang 等，哈工大）— NeurIPS 37(2024), DOI 10.52202/079017-1239 | 10M 参数，mask 双自监督+时空对齐；**arXiv id 未核实到** |
| BIOT — arXiv:2305.10351 | **2023 (NeurIPS 2023) 非 2024-26**；CHB-MIT +3%/+4% balanced acc，非 MI 任务 |
| MIRepNet — arXiv:2507.20254 → KBS 2026, 343:115966 | **首个 MI 专用基础模型**；<30 trials/class 适配、7 预训练/5 下游、47 被试 SOTA、5.2M 参数；逐数据集 acc 在图片里未取到 |
| CTNet — Sci Rep 14(1):20237 (2024), DOI 10.1038/s41598-024-71118-7 | **同一模型两口径**：subject-specific IV-2a 82.52%/IV-2b 88.49%；cross-subject 58.64%/76.27% |
| MOABB — arXiv:2404.15319 (2024) | 30 pipeline×36 数据集（MI14/P300 15/SSVEP 7），Riemannian 整体最优；**无统一单一 acc，不可引用「一个 SOTA 数」** |
| PhysioNet EEGMMIDB 官方页 DOI 10.13026/C28G6P | 109 被试、64 通道、160Hz、run4/8/12 为左右手 MI；**官方不提供任何 acc 基线** |

侵入式里程碑（Nature 系验号）：*An instantaneous voice-synthesis neuroprosthesis*，Nature 644:145-152 (2025)，DOI 10.1038/s41586-025-09127-3，256 微电极单例；*A streaming brain-to-voice neuroprosthesis*，Nat Neurosci 28:902-912 (2025)，DOI 10.1038/s41593-025-01905-6，80ms 增量。

**证伪/纠正**：① EEGPT 是两个同名不同工作——2410.19779（Yue，已改 BrainGPT）≠ NeurIPS2024 Wang 等（arXiv 号未核实到），互安 id 即错；② BIOT 是 2023 不是新工作；③ MIRepNet 才是首个 MI 基础模型。

**0.7778 的诚实口径**：属 **subject-specific / within-subject**（数据全来自 S001 单被试、CSP 按单被试拟合），应和 CTNet subject-specific 82-88% 一栏比——我们的 0.7778 低于该档，是**传统 ML 基线，不是 SOTA**。**绝不能与 cross-subject 58-76% 比**（那档更低，误放会高估我们）。EEGMMIDB 单被试仅 90 trials vs BCI IV-2a/2b 9 被试 288/120 trials，不可等值；AUC 0.8775 不可换算 acc 对标。**留白**：NeurIPS EEGPT arXiv id、MIRepNet 逐数据集 acc、PhysioNet 官方 acc（不存在）、Neuralink 同行评审论文（未核实到）——不填数。

**审稿级重估（`bench_eeg_rigorous.py`，已实测）**

单 seed 0.7778 其实乐观了。三个检验揭示数字的脆弱性：

| 检验 | 结果 | 判断 |
|---|---|---|
| 多 seed 5-fold（42/0/7/2024/123） | acc 均值 **0.7600±0.0514**，range [0.6889, 0.8222]；auc 均值 0.8134±0.0360 | seed 抖动幅度 0.13，单 seed 0.7778 只是其中一次抽样 ⚠️ |
| bootstrap CI（2000 次，seed42 的 OOF） | acc 0.7778 **[0.6444, 0.8889]**；auc 0.8775 [0.7640, 0.9585] | 区间很宽、下界 0.644 接近 chance，45 试次样本太小 |
| 跨 run 泛化（leave-one-run-out） | 留 run4=0.80、留 run8=0.80、留 run12=0.7333，均值 0.7778±0.0314 | 跨 session 掉到 0.73，session 间漂移存在 |
| 标签置换检验（60 次） | null 均值 0.4837±0.0776，95th=0.6011；真实 acc 0.76，**经验 p=0.0164** | 显著高于随机（p<0.05），但 60 次置换分辨率有限 |

产物：`data/eeg/eeg_rigorous_metrics.json`。结论：CSP+LR 在单被试 45 试次上确实有信号（置换 p=0.016），但 0.7778 这个点估计不稳——诚实的写法是 **acc 0.76±0.05（多 seed）、95% CI [0.64, 0.89]**，且明确是 subject-specific 基线、低于 CTNet 82-88% 档。

## 五、跨方向总表：数字的真实口径（深挖核心产出）

| 原作品集表述 | 深挖后的诚实表述 | 口径问题 |
|---|---|---|
| 影像 ResNet18 AUC 0.9741 超过 CNN | ✅ 保留，但写区间 **0.9721 [0.957, 0.983]**，注明迁移学习 vs 从头训练不可对标 SOTA | seed 抖动 + SOTA 口径 |
| 制药 ECFP4+MACCS+desc AUC 0.9405 | ✅ 保留，补 **去重+scaffold split 0.9413 [0.904, 0.972]**；注明 random/scaffold 不可对标 MoleculeNet 0.714 | 64 个重复 SMILES + split 实现 |
| 单细胞 126 对显著通讯 | ⚠️ 第二轮审稿重估：BH-FDR q<0.05 后 **83 对**；第八轮 res=1.0 从 `.h5ad` 邻居重跑为 194 对，检验底物不同需分列 | 630 次检验未校正 + 后续重跑口径 |
| 单细胞 res=1.0 得 10 群 | ⚠️ 补注：**res=1.0 是社区值，官方教程 0.5/0.7**；跨 res ARI 0.63–0.93 | 分辨率敏感 |
| 细胞图像分割 230 核 | ✅ 保留，补 **36 组参数 CV=0.075**、面积 142.7 [134.1,153.0]；第五轮补 DSB2018 金标准 Dice 0.7765/0.8547（Cellpose3），注明是 2D 核分割非 3D 类器官 | 参数敏感 + 对象口径 |
| EEG CSP test acc 0.7778 | ⚠️ 降级为 **0.76±0.05（多 seed）、95% CI [0.64,0.89]**；置换 p=0.016；明确 subject-specific、低于 CTNet 82-88% 档 | 单 seed 抖动 + 样本小 + 口径 |

## 六、交付与复现

六个审稿级脚本（均本机实测、stdout 数字落报告，非编造）：

| 方向 | 脚本 | 审稿级检验 |
|---|---|---|
| 影像 | `bench_imaging_rigorous.py` | ResNet18 迁移学习 + 1000× bootstrap CI（GPU） |
| 制药 | `bench_mol_rigorous.py` | v1 scaffold split（有协议缺陷，保留作对照） |
| 制药 | `bench_mol_rigorous_v2.py` | canonical 去重 + DeepChem scaffold split + bootstrap CI（**推荐**） |
| 单细胞 | `bench_scrna_rigorous.py` | Leiden 聚类 ARI 稳定性 + BH-FDR 多重检验校正 |
| 细胞图像 | `bench_organoid_rigorous.py` | 36 组参数敏感性 + 2000× bootstrap CI + 加噪鲁棒性（CPU） |
| EEG | `bench_eeg_rigorous.py` | 5-seed 稳定性 + bootstrap CI + 跨 run 泛化 + 60 次标签置换（CPU） |

文献核实覆盖全部五个方向，前沿引用全部经期刊 abs 页或 arXiv 号-题一致验号。证伪 / 纠正的条目：
- 上一轮的 4 个 id：scGPT 2304.05360 / scBERT 2207.09583 / Uni-Mol 2302.02211 / MolCLR 2111.14088（剔除）
- 本轮类器官：MorphoOrgaAgent 正确号 arXiv:2609.08696（近似号 2609.08669/2509.08696/2609.08966 均错）；PMID 42687608 张冠李戴剔除
- 本轮 EEG：EEGPT 两个同名工作别互安 id（2410.19779 已改 BrainGPT ≠ NeurIPS2024 Wang 等）；BIOT 是 2023 非新工作；MIRepNet 才是首个 MI 基础模型；LaBraM/MOABB 摘要无 MI 不能称「MI SOTA」

**留白（核实不到就不填数）**：2024–2026 BBBP/PneumoniaMNIST 无权威持续更新 SOTA 榜单；类器官无官方 SOTA 榜单（里程碑标签不写分数）；PhysioNet 官方不提供 acc 基线；NeurIPS EEGPT arXiv id、MIRepNet 逐数据集 acc、Neuralink 同行评审论文未核实到。

同步到开源仓库 github.com/aidless/bme-zero-hardware，present 报告与脚本。

---

## 七、第四轮：外部验证、跨被试与概率校准（2026-11-24）

> 前三轮的重新评估都还在**同一个数据集内部**（BBBP 内换 split、S001 内换 seed、PBMC3k 内换 res）。审稿人真正的下一问是："**换个数据集、换个被试，还行吗？概率可信吗？**" 本轮用三个新方向回答：BACE（第二分子数据集）、DermaMNIST（第二影像数据集）、EEGBCI S2-5（跨被试），外加一轮概率校准。结论是判别力、泛化力、概率可信三件事里，前面的单数字只证明了第一件的一部分。

### 7.1 制药 · 换数据集 BACE：融合增量不再显著

第二个 MoleculeNet 数据集 BACE（BACE1 抑制剂二分类，1513 分子，URL 用小写 `bace.csv`，大写返回 403；sha256 `f3fb9ce9…737`）。canonical SMILES 去重后仍 1513（无效 0、重复 0、标签冲突 0），671 个 Bemis-Murcko scaffold，DeepChem 式 scaffold split 1210/151/152，三集合 scaffold 重叠 0。

| 表征 | random AUC [95% CI] | scaffold AUC [95% CI] |
|---|---|---|
| ECFP4-2048 | 0.8805 [0.843, 0.914] | 0.8909 [0.834, 0.940] |
| MACCS-167 | 0.8674 [0.824, 0.907] | 0.8654 [0.797, 0.921] |
| ECFP4+desc | 0.8862 [0.850, 0.919] | **0.9027 [0.846, 0.950]** |
| ECFP4+MACCS+desc（2223 维融合） | **0.8912 [0.856, 0.923]** | 0.8998 [0.843, 0.947] |

- **配对 bootstrap（融合 − 单 ECFP4）**：random +0.0108 [−0.000, +0.022]、scaffold +0.0088 [−0.005, +0.024]，**两处 CI 都跨 0**。融合是两个数据集上都为正的小增量，但在 BACE 上统计不显著；scaffold 上 `ECFP4+desc`（0.9027）还略高于完整融合（0.8998）。所以**"融合永远最优"不成立**，诚实写法是"融合稳定为正、幅度小且不显著"。
- **5 seed 分解**：融合 scaffold 同时重切分+换 RF seed → 0.8882±0.0197（range 0.862–0.913）；固定切分只换 RF seed → 0.8980±0.0012。**split 扰动比模型 seed 扰动大一个数量级**——真正的方差来源是数据怎么切，不是随机种子。
- **口径**：MoleculeNet 原文（arXiv:1703.00564v3）BACE 在 **Table 5**（不是 Table 6）：RF 0.867±0.008 / KernelSVM 0.862±0.000 / GC 0.783±0.014 / Weave 0.806±0.002（已 web_fetch 证伪任务给的错映射——0.783 是 GC 不是 RF）。我们的 0.8998 高于官方 RF +0.033，但官方是 GP 调参三次平均、默认 ECFP4 位数未钉死，我们是固定 RF500、2223 维融合、canonical 去重、自实现 80/10/10 scaffold 填充，CI 只反映 test 抽样方差——**只能作定性外部验证，不写同口径 SOTA 超越**。描述子 StandardScaler 在全量去重数据上拟合（忠实 BBBP v2，但非严格 train-only），已记入 limitations。

### 7.2 影像 · 换数据集 DermaMNIST：协议可迁移，口径不可比

第二个 MedMNIST 数据集 DermaMNIST（7 类皮肤病，官方划分 7007/1003/2005，类别 5 占 test 66.9% 长尾明显）。同一套 ResNet18 ImageNet 迁移协议，条件 Lambda 处理通道（灰度 repeat 成 3 通道、RGB 保留——无条件 repeat 会得到 9 通道触发 conv1 shape 错，已实测修正），val macro-AUC 选模选中 finetune epoch 2。

| 指标 | 实测 | 95% CI（1000×分层 bootstrap） |
|---|---|---|
| test accuracy | 0.7751 | [0.7601, 0.7900] |
| macro-AUC | 0.9343 | [0.9254, 0.9429] |
| ECE(15 bins) | 0.0539 | — |
| multiclass Brier | 0.3200 | — |

- 最弱类 class4 melanoma AUC 0.8797、次弱 class2 0.8913，混淆矩阵里 class2/4 大量误判成占多数的 class5。
- **口径**：官方 medmnist.com benchmark 列 DermaMNIST ResNet-18(224) AUC 0.920 / ACC 0.754，本轮数值略高但预训练与上采样路径未对齐，**只作参考不宣称 SOTA**。与 PneumoniaMNIST 二分类 AUC 0.9721 在指标定义、类别数、难度上都不同，**区间不可直接相减**。可写的结论是：协议在更难的多类任务上仍达到较高判别力（macro-AUC 0.934）和中等准确度（0.775），少数类与概率过度自信是后续点。

### 7.3 EEG · 换被试 S2-5：0.76 塌到近随机（本轮最关键）

前三轮的 S001 acc 0.7778 全来自**单个被试**。本轮换 EEGBCI subject 2–5（每人 runs 4/8/12、45 trials），做 subject-specific 5-fold 与 leave-one-subject-out（LOSO）。

- **先修一个确定性 bug**：首版 `bench_eeg_cross_subject.py:93` 用 `(prob>=0.5).astype(int)` 得 0/1，但真实标签是 {1,2}，导致所有 y=2 判错、subject-specific acc 被系统性压到 0.2444（AUC 不受影响）——**AUC 正常不能证明 acc 正确**。改成 `np.where(prob>=0.5,2,1)` 整脚本重跑（144s），并用原 `mini_project_eeg.py` 同款路径独立复核 S002=0.4889 一致。
- **subject-specific**（5-fold OOF）：S2 0.4889 / S3 0.5778 / S4 0.5556 / S5 0.4889，macro acc **0.5278**、macro AUC 0.5741——连单被试内的换人基线都只有 0.53。
- **LOSO**（留出被试完全不进 fit/缩放/阈值）：逐被试 acc 0.4889/0.4444/0.4222/0.6222；**pooled acc 0.4944、AUC 0.4851**，bootstrap CI acc [0.4222, 0.5667]、AUC [0.3979, 0.5701]，相对 macro 掉 3.33pp / AUC 掉 0.0891。
- **判读**：CI 覆盖 0.5，**本小样本 CSP+LR 协议下无跨被试优势的任何证据**。S001 的被试内信号在所测 CSP+LR 跨被试协议下没有稳定迁移；证据支持协议依赖性，不足以把高分直接归因为"幸运抽样"。文献 CTNet subject-specific 82–88% vs cross-subject 58–76% 的量级，在本复现里表现为 0.53→0.49，而非 0.76→0.58–0.76（本协议整体低于 CTNet 的深度模型）。**这是全部四轮里对原始作品集最不利、也最该写进简历口径的一条**。

### 7.4 概率校准：BBBP 可信，EEG 严重失校准

新增 `bench_calibration.py`：对 BBBP（ECFP4+RF）和 EEG（CSP+LR）的 OOF 概率算 ECE(15 bins)/MCE/Brier/LogLoss/sharpness，并做 temperature scaling（对半切，避免同批 fit+eval）。踩坑：RF `predict_proba` 给精确 0/1，取 logit 会除零，变换前 clip 到 [1e-6, 1−1e-6]。

| 数据集 | n | ECE | MCE | Brier | LogLoss | temperature scaling |
|---|---:|---:|---:|---:|---:|---|
| BBBP | 2039 | **0.0409** | 0.2855 | 0.0853 | 0.2956 | T=0.877，test-half ECE 0.0365→0.0375（本就校准，无需） |
| EEG S001 | 45 | **0.1521** | 0.6758 | 0.1425 | 0.4294 | T=0.891，ECE 0.2187→0.1694（仍超标） |

BBBP 概率基本可信（ECE<0.05）；EEG 严重过度自信（ECE 0.152，MCE 0.676）+ 45 试次小样本，temperature scaling 也救不回来。叠加第三轮的多 seed 不稳（0.76±0.05）和本轮的跨被试塌缩（0.49），EEG 这个数字有两层独立警告。

### 7.5 第四轮交付与新增脚本

| 方向 | 脚本 | 新增检验 |
|---|---|---|
| 制药 | `bench_mol_bace.py` | 第二数据集 BACE + 4 表征对比 + 配对 bootstrap + 5-seed 分解（含 `--selftest`） |
| 影像 | `bench_imaging_derma.py` | 第二数据集 DermaMNIST 7 类 + macro-AUC + 校准 + 混淆矩阵（GPU） |
| EEG | `bench_eeg_cross_subject.py` | S2-5 跨被试 LOSO + 标签阈值 bug 修复 + 12 EDF sha256 |
| 校准 | `bench_calibration.py` | ECE/MCE/Brier/LogLoss + temperature scaling（对半切） |

新增实测档案：`notes/2026-11-25-{bace-external-validation,derma-external-validation,eeg-cross-subject,calibration-analysis}.md`，指标 JSON 在 `data/{bace_rigorous_metrics.json,derma_rigorous_metrics.json,calibration/calibration_metrics.json,eeg/eeg_cross_subject_metrics.json}`，图在 `figures/{derma_reliability,derma_confusion,eeg_cross_subject,calibration_bbbp,calibration_eeg}.png`。文献核实覆盖全部新方向（BACE 的 MoleculeNet Table 5 映射已 web_fetch 证伪错值）。

**第四轮净结论**：判别力（单数据集 AUC）、泛化力（跨数据集/跨被试）、概率可信（ECE）是三件独立的事；本作品集在判别力上有扎实数字并配齐 CI，但跨被试泛化（EEG 0.49）和概率校准（EEG ECE 0.152）暴露了明显短板——这些是比"超过 SOTA"更值得写进简历讨论部分的诚实发现。

---

## 八、第五轮：把 21 项动作清单逐条做完（2026-11-25/26）

> 第四轮结束后列了 21 项"有价值动作"，按 P0 硬伤 / P1 验证 / P1 文献 / P1 产出 / P2 工程分五档。本轮把其中可在本机做的全部做完，派四路子代理并行，主会话做文献留白与工程收口。核心增量是：把第四轮暴露的三个短板（EEG 跨被试、scaler 泄漏疑虑、0.23 gap）逐个查清，并在第三、第四个数据集上验证"融合永远最优"这句话到底成不成立。

### 8.1 P0 硬伤逐条修复

| 编号 | 动作 | 实测结论 |
|---|---|---|
| P0-1 | EEG 跨被试扩到 9 人 + 强模型对照 | CSP+LR 的 LOSO pooled acc 0.5185、CI [0.4691, 0.5704] 覆盖 0.5（泛化仍不成立）；换 Riemannian TangentSpace+LR 后 pooled acc 0.5802、CI [0.5333, 0.6272] 不含 0.5，AUC 配对提升 +0.0965、CI [0.0259, 0.1691] 排除 0，逐被试 7 胜 2 平 0 负，McNemar p=0.052 为边界值 |
| P0-2 | EEG 跨被试概率校准 | CSP raw ECE 0.0696 → temperature 0.0158；Tangent raw ECE 0.2510 → isotonic 0.0509（ECE 最优），但 proper score（Brier/LogLoss）仍是 temperature 最优 |
| P0-3 | 制药 scaler 改严格 train-only | BBBP 三表征 ΔAUC = 0 / +0.0004 / −0.0002，BACE = 0 / −0.0011 / −0.0009：全量拟合 scaler **构成预处理泄漏**（train 均值与全量均值确有差异），但在本实验指标上的影响 <0.002，未造成实质性能变化 |
| P0-4 | 0.23 gap 根因归因 | 第五轮初报：我们 BBBP scaffold 0.9384 vs MoleculeNet 官方 RF 0.714 差 0.2244；六项配置全部切到官方同款后降到 0.7018，**累计降幅 0.2366**。其中单切 DeepChem split 的观察降幅 0.2188，约占官方 gap 的 97.5%，但 test 集不同且没有配对 CI。第六轮预注册换了另一组 train/test 规模（1750/225 vs 1777/198）后只值 +0.0517、CI 跨 0，因此该 97.5% 只能视为未配对的单因素观察比值，不能当稳定因果归因 |
| P0-5 | 收紧融合表述 | 见 8.2 ClinTox——第三个数据集上融合显著劣于 MACCS，原"融合最优"表述已全面收紧 |

**8.1 的关键判读**：P0-1 是好事也是坏事——换对模型（黎曼切空间）后 EEG 跨被试 ensemble 协议下有弱—中等证据（AUC 提升 CI 排除 0），但 McNemar p=0.052 恰在边界，只能写"弱证据、待更大样本复现"，不能写成"已解决跨被试问题"；第六轮把预测规则冻成单次 fit 后，两臂优势均消失。P0-3 确认全量 scaler 确实是预处理泄漏，只是性能影响 <0.002；P0-4 的组合降幅 0.2366 与 split 单项观察比值 97.5% 必须分开写，后者不是配对因果归因。

### 8.2 P1 验证扩展：三个新数据集再度改写结论

**ClinTox（第三分子数据集，P1-9）**：endpoint 用 CT_TOX（下载文件为 FDA_APPROVED + CT_TOX 两列，不是 HIV；gzip sha256 `7324a84a…9697`）。1484 行 → canonical 去重 1461（无效 4 / 重复 19 / 冲突 19），正例仅 7.05%，scaffold split 1168/146/147。

| 表征 | scaffold AUC（5 seed 均值±std） | random AUC | 配对融合−MACCS（scaffold） |
|---|---|---|---|
| ECFP4-2048 | 0.6760±0.0160 | 0.8623 | — |
| **MACCS-167** | **0.8949±0.0047** | **0.9444** | 融合 −0.0901，CI [−0.1508, −0.0349] 显著为负 |
| ECFP4+desc | 0.6802±0.0150 | 0.8708 | — |
| 融合 2223 维 | 0.8036±0.0165 | 0.9188 | 见左 |

融合相对 ECFP4、ECFP4+desc 显著为正，但**相对 MACCS 显著为负**——这是第三个数据集上"融合永远最优"被推翻（BBBP 融合微升不显著、BACE 融合不显著、ClinTox 融合显著更差）。三个数据集一致的诚实写法是：**融合相对单 ECFP4 稳定为正、幅度小，但不是普适最优，MACCS 在稀疏高不平衡端点上更强**。

**类器官金标准（P1-6）**：用 DSB2018 / BBBC038 stage1_train（32 图，CC0）把 COCO polygon 栅格化为实例 mask，跑同一条 Otsu+watershed 流水线算逐图 Dice/IoU，并加一个更强方法对照。基线（sigma2 / min_dist10 / peak3）Dice **0.7765** [0.7452, 0.8055]、IoU 0.6428；256 尺寸自适应版 Dice 0.8041 [0.7777, 0.8302]，配对 adapt−baseline +0.0276 [0.0145, 0.0419]（26/32 更好）；**Cellpose3 nuclei 对照 Dice 0.8547** [0.8160, 0.8853]，配对 Cellpose−adapt +0.0506 [0.0154, 0.0765]（29/32 更好）——传统 Otsu+watershed 与专用模型之间有可量化的差距。oracle 逐图取最优 0.8068 是调参上界、不是泛化。96 个 mask 从 npz 复算 Dice mismatch=0。踩坑：Cellpose 初版用 uint8 + 固定 diameter=60 得错误值 0.0876，改 float32 + 自动直径后才得 0.8547，失败与修正都记进 run.log。边界：2D HeLa/DSB 核 Dice ≠ 3D 类器官质量，体积 Dice、囊腔形态、跨设备泛化仍需 3D 人工体积标注。

**单细胞分辨率与跨组织（P1-7 / P1-10）**：PBMC3k 在 res=0.5/0.7/1.0 下 Leiden 得 7/8/10 群，ARI 0.5878/0.6312/1.0；通讯 BH-FDR 显著对数 96/125/194（res=1.0 从 .h5ad kNN 重跑为 194，与更早 83/126 的口径不同，属脚本重跑值，按本报告以重跑值为准）。官方常用 res=0.7 下 B/单核/血小板/T 主要谱系仍可辨，但 NK 与 cycling 细分不再保持。跨组织用 10x heart_1k_v3，实测是 **mm10 小鼠心脏**（跨组织+跨物种），QC 1011→879→146 细胞、8 群；8/8 人类 PBMC canonical marker 符号均不匹配，心脏主群由 Tnnt2/Myh6/Actc1 与 Col1a1/Dcn 定义，ComBat 仅 smoke test。**组织边界一句话**：marker 与通讯结论只在组织、物种、批次、聚类分辨率内成立，不可直接外推。

**影像跨数据集（P1-8）**：新增 `bench_imaging_extra.py`，在 PathMNIST（9 类）与 RetinaMNIST（5 类）上跑同一套 ResNet18 ImageNet 迁移协议 + val macro-AUC 选模 + 1000× 分层 bootstrap + ECE。踩坑：medmnist 3.x 用 `INFO[name]["label"]` 而非 `cls.info`；PathMNIST 无 `.samples` 属性；多类 Brier 用 `np.eye` one-hot。

| 数据集 | 规模（train/val/test） | test macro-AUC [95% CI] | test acc | ECE(15) |
|---|---|---|---|---|
| PathMNIST（9 类组织病理） | 89996/10004/7180 | **0.9919** [0.9908, 0.9930] | 0.9104 | 0.0476 |
| RetinaMNIST（5 类视网膜眼底） | 1080/120/400 | **0.7422** [0.7036, 0.7788] | 0.5475 | 0.0846 |

这组结果是"协议可迁移性有边界"的直接证据：同一套迁移学习在组织病理上达到 0.99 高判别力，但在小样本、类别不均衡、需要细粒度眼底判读的 RetinaMNIST 上掉到 0.74 / acc 0.55。加上第四轮的 DermaMNIST 0.9343，影像在三个不同数据集上是 0.99 / 0.93 / 0.74 的梯度——**难度由数据集决定，不是单一数字能代表的**；且三者的类别数、指标口径、预训练路径都不同，不可横向相减或宣称 SOTA。（结果落 `data/imaging_extra_metrics.json`。）

### 8.3 P1 文献留白收口

- **EEGPT id 坐实**：官方 NeurIPS 2024 页（hash `4540d267…`）确认 Guagnyu Wang 等、NeurIPS 37(2024) Main、DOI 10.52202/079017-1239、10M 参数、code github.com/BINE022/EEGPT，**官方页无 arXiv id**——此前"arXiv 号未核实到"结论坐实，统一改用 DOI 引用。
- **MIRepNet 逐数据集 acc 留白**：deepwiki 页显示结果在 asset/*.jpg 图片里、正文无逐数据集 acc 表格；本机 modlens 视觉桥未配置（实测报 "No vision provider is set up"），两条通道都取不到，**如实留白不编数字**。
- Neuralink PRIME 为 ClinicalTrials.gov NCT06429735（临床试验注册，非同行评审论文）；本轮未核实到 Neuralink 同行评审论文，继续留白。

### 8.4 P1 产出 / P2 工程

| 项 | 交付 |
|---|---|
| requirements 锁版本 | numpy 2.5.2 / pandas 2.3.3 / sklearn 1.9.1 / torch 2.14.1+cu130 / torchvision 0.29.2+cu132 / medmnist 3.0.2 / rdkit 2026.09.1 / scanpy 1.12.6 / scikit-image 0.26 / mne 1.13.2 / pyriemann ≥0.6 |
| FETCH_DATA 补 5 节 | BACE（小写 bace.csv）/ DermaMNIST / ClinTox / heart_1k_v3 / BCI IV-2a |
| README 短板表 | 明列六个数字无一 SOTA + 修 BME-DEEP-DIVE.md 链接（在仓库根不在 docs）+ 补验证 notes |
| 回归测试 | `smoke_test.py` 静态检查（语法编译 / README 链接 / metrics JSON schema / figures 非空），实测 5/5 PASS |
| claim ledger | `bme-claim-ledger.json` 9 个核心数字绑脚本，`research_ledger verify` 9/9 PASS |
| 简历口径审计 | `notes/2026-11-25-BME-简历口径审计.md`：6 条声称逐条给"实测 / 判定 / 替代说法"，不改简历正文（共享写点 + 事实闸） |

**第五轮净结论**：21 项里 P0 五项全部完成复核或修正，P1 验证项把"融合最优""跨被试不可用"两条都改写成更精确的口径——融合只在相对单 ECFP4 时点估计为正、在 ClinTox 上显著不如 MACCS；EEG 换黎曼模型后在 ensemble 协议下有弱—中等跨被试证据但仍处 McNemar 边界。真正沉淀下来的不是更高的分数，而是把每个数字的可信边界钉死：全量 scaler 是真实泄漏但性能影响 <0.002；0.23 gap 中 split 单项只给未配对观察比值，组合配置总降幅是 0.2366；跨被试 CI 是否覆盖 0.5；概率 ECE 能不能被校准救回。

---

## 九、第六轮：预注册与选择效应——把判定规则冻在跑之前（2026-11-26）

前五轮所有判定都是**事后**写的：看到 AUC、CI、p 值之后再决定"这算不算优势""那算不算显著"。这在方法学上留了一个口子——分析者自由度（analysiser degrees of freedom）会让"事后挑出来的显著"带有选择效应。第六轮引入预注册（preregistration）：把唯一主指标、比较臂、判定阈值在跑之前写死并冻结 sha256，脚本运行时先验签、不符即拒跑，跑完按冻结规则机械判定，不允许事后改口径。

### 9.1 冻结的两份预注册

| 预注册 | 冻结 sha256（前 12） | 唯一主指标 | 判定阈值（跑前写死） |
|---|---|---|---|
| PREREGISTRATION-1-EEG-crosssubject.md | `9b3758ff919c` | pooled LOSO accuracy（9 折 405 trial 级 OOF） | B 臂（黎曼）acc 95% CI 下界 > 0.5 → 有跨被试优势；B−A 配对 CI 排除 0 → 优于 CSP |
| PREREGISTRATION-2-Mol-split-effect.md | `8254b930074a` | AUC(ours_shuffle) − AUC(deepchem_order)，同 RF500 + ECFP4-2048 | 配对 bootstrap CI 排除 0 → split 实现差异有可测效应；跨 0 → 无证据、0.23 gap 归因须重述 |

两份文件的 sha256 记入 `data/prereg/FREEZE.log`（`frozen_at=2026-11-25T08:40:45-08:00`）；`bench_prereg_eeg.py` / `bench_prereg_mol.py` 开头都先 `check_prereg()` 校验当前文件 sha256 与冻结值一致，不一致直接 `SystemExit`。这是把"跑后改判定"这条路从代码层堵死，而不是靠自觉。

### 9.2 预注册 2 · 制药 split 实现差异——一个反转

BBBP canonical 去重后 1975 个有效分子、1025 个 Bemis–Murcko scaffold，同一 RF500 + ECFP4-2048，只切换 scaffold split 的实现：

| 切分实现 | train/test | test AUC |
|---|---|---|
| ours_shuffle（同簇大小平局随机洗牌、升序填） | 1750 / 225 | 0.7616 |
| deepchem_order（按 (len, first_index) 降序填） | 1777 / 198 | 0.7099 |

差值 **+0.0517，配对 bootstrap 95% CI [−0.0518, +0.1531] 跨 0 → 按冻结规则判「无证据」**。注意这里两套切分的 test 集不同，严格配对不可行，CI 用各自 test 独立重采样后作差，属保守估计，但结论方向不受影响：区间明确跨 0。

**这条结果反转了第五轮的 gap 归因**。第五轮报"0.23 gap 中 97.5% 由 scaffold split 实现差异解释"，那是用**单因素逐切**：把 6 个因素一次性全切到官方配置得 −0.2188，再把这个总降幅记到 split 名下——但那是"6 因素组合"的效应，不是 split 单因素的效应。本预注册只切 split 一个因素并给出配对 CI，结果 split 单独只值 +0.05 且不显著。诚实的重述是：**0.23 的 gap 由多个配置差异叠加而成，split 实现差异是其中一部分但不能单独扛下 97.5%；单因素隔离后它本身不显著**。这正是预注册的价值——它把一个"听起来很确定"的事后归因打回了带区间、可证伪的陈述。

（结果落 `data/prereg/prereg_mol_metrics.json`，判定 `ci_excludes_0=false`；脚本踩坑：MurckoScaffoldSmiles 要传 `mol=` 而非字符串、split 组索引须 `np.asarray(dtype=int)`，均已修并复跑。）

### 9.3 预注册 1 · EEG 跨被试两臂对照——ensemble 优势在冻规则后消失

9 名被试 × 45 trials = 405，留一人交叉（LOSO），两臂用同一批留出被试的 trial 级 OOF：

| 臂 | pooled LOSO acc [95% CI] | AUC | ECE |
|---|---|---|---|
| A = CSP+LR | 0.5086 [0.4593, 0.5556] | 0.5043 | 0.4876 |
| B = 黎曼 TangentSpace+LR | 0.4494 [0.4000, 0.4988] | 0.4497 | 0.7209 |

- **主判定**：B 臂 acc 的 95% CI 下界 = 0.4000 ≤ 0.5 → 按冻结规则判「无跨被试优势证据」。两臂 CI 都覆盖 0.5，pooled 层面对运动想象二分类都接近随机。
- **次判定**：B−A 配对差 = −0.0593，CI [−0.1210, +0.0025] 跨 0 → B 不优于 CSP，且点估计方向为负（黎曼臂在这批数据上反而更差）。

这与第五轮 `bench_eeg_extended.py` 的"B 臂 LOSO pooled acc 0.5802 CI [0.5333, 0.6272]、不含 0.5、AUC 配对 +0.0965 排除 0"**直接冲突**。查明差异不是数据也不是随机性，而是**预测规则这个分析者自由度**：第五轮 B 臂用"训练集 stratified 5-fold 的 5 个折模型对留出被试的 prob 取平均"做 ensemble 预测，预注册脚本 B 臂是**训练集一次 fit 直接预测**；同时第五轮 CSP 臂配置与预注册（CSP n_components=4 / reg=0.01 / log=True）也不完全一致。换言之，"黎曼模型有弱跨被试优势"这个第五轮结论，依赖于一个**事后选择的 ensemble 预测规则**；把规则冻成最朴素的单次 fit 后优势消失。这正是预注册要抓的选择效应——同一份数据、同一个模型族，换一个事先没写死的预测细节，显著性就没了。

另两处诚实标注：① 预注册文件 B 臂写的是 `TangentSpace(metric='riemann', ts=10)`，实测 pyriemann 0.12 无 `ts` 参数（签名为 `tsupdate=False`），脚本按可运行实现改为 `tsupdate=False`，**判定规则（主指标/阈值/臂类别）未动但实现细节与冻结文件字面有一处出入**，在此披露而不掩盖；脚本运行前仍严格校验预注册文件 sha256 与冻结值一致。② 两臂 ECE 极高（0.49 / 0.72），因为这是在跨被试 LOSO OOF 上算的——跨被试概率比被试内校准场景更极端更错，第五轮在被试内 OOF 上测得的 CSP ECE 0.0696 不可移用到这里。

（结果落 `data/prereg/prereg_eeg_metrics.json`，两判定布尔均 `false`，27 个 EDF 的 sha256 在第五轮 `eeg_extended_metrics.json` 已登记，本轮复用同一缓存、无重下。）

### 9.4 第六轮净结论

预注册把前五轮两个"看起来挺确定"的结论都改写了：

1. **split 实现差异**：从"解释 97.5% 的 0.23 gap"降级为"单因素只值 +0.05、CI 跨 0、不显著"。gap 是多因素叠加，split 不能单独扛大头。
2. **EEG 跨被试优势**：从"黎曼 ensemble 有弱—中等优势"降级为"冻成单次 fit 规则后两臂都无证据，B 臂点估计还略差于 CSP"。优势来自一个事后选择的 ensemble 细节，不是模型族本身。

两处反转都不是因为结果"变差"，而是因为把**分析者自由度**（选哪个因素的归因、选哪种预测规则）预先关掉后，事后挑出来的显著回归到它真实的证据强度。五个方向所有的数字继续保持"放回真实口径 + 带区间 + 可证伪"的处理方式，不写任何 SOTA 宣称。至此六轮深挖（核实 → 审稿级重估 → 类器官/EEG 补齐 → 外部验证/校准 → 21 项清单 → 预注册）全部收口。


---

## 十、第七轮：把前沿基础模型拉到我们数据上做同协议 head-to-head（2026-11-26）

前六轮有一个反复出现的措辞：*"口径不同，不能写超过 SOTA"*。我们核实了 PanDerm、Rad-DINO、scGPT、Geneformer 等一堆前沿模型，却**从未真正把它们跑在我们自己的数据上**——对比永远是"我们的数字 vs 文献里的数字"，跨预训练数据、跨协议、跨切分，只能定性。第七轮补上这个缺口：把前沿视觉基础模型 **Rad-DINO** 真的下载下来，冻结特征 + 同一线性探针，在同一 test split 上和我们的经典 backbone 做**可控变量的配对对比**。

### 10.1 为什么选 Rad-DINO（文献核实 🟢）

| 项 | 内容 |
|---|---|
| 模型 | microsoft/rad-dino，ViT-B/14，CLS 768 维，权重 330.3 MB |
| 出处 | arXiv:2401.10815（标题 *Exploring scalable medical image encoders beyond text supervision*，注意标题里无 "Rad-DINO" 字样）；期刊版 Nature Machine Intelligence 2025 |
| 预训练 | 从 dinov2-base 出发，在胸片（CXR）上自监督 finetune |
| 为何对口 | 我们的 PneumoniaMNIST 就是胸片，**预训练数据域与任务域一致**——这是前六轮我们与 ImageNet 模型对比时最大的口径不齐 |
| 权重获取 | `hf_hub_download("microsoft/rad-dino", "model.safetensors")`，hf.co API 200（hf-mirror 返回 308） |
| 环境 | `pip install rad-dino --break-system-packages`；extract_features 要 PIL.Image，传 tensor 会触发 AutoImageProcessor 的 values outside [0,1] 报错 |

 Nature 正文页 `s42256-024-00965-w` 本轮 web_fetch 30s 超时未直取，故期刊卷期页码标 🟡，核心事实（ViT-B、胸片自监督、arXiv 号-题一致）由 arXiv abs 与 HF 官方卡坐实。

### 10.2 单臂结果：冻结特征 linear probe 就追平端到端 finetune

协议：Rad-DINO 冻结，抽 CLS 768 维特征 → StandardScaler + LogisticRegression（无微调、无超参搜索、无 val 选模），PneumoniaMNIST 官方 split，2000 次分层 bootstrap，ECE-15bin。

| split | AUC | Acc |
|---|---|---|
| train (4708) | 1.0000 | 1.0000 |
| val (524) | 0.9911 | 0.9637 |
| **test (624)** | **0.9735 [0.9633, 0.9827]** | **0.8910 [0.8654, 0.9151]** |

test ECE=0.1015（沿用被批评过的探针，**说明存在失校准；偏差方向需可靠性图确认，不直接写成偏高估**）。**关键观察**：一个完全冻结、只做线性探针的胸片预训练模型，test AUC 0.9735 就摸到了我们 ResNet18 端到端 ImageNet 迁移 finetune 的 0.9741——而且线性探针连 val 都没用来选模。train=1.0 / test=0.9735 的落差说明线性探针在训练集上是完全拟合的，但泛化仍强。

### 10.3 同协议 head-to-head：固定协议、变量含域与架构

这是本轮真正的产出。`bench_frontier_headtohead_v2.py` 把 **两个 backbone 都冻结、都用同一个 StandardScaler+LR 探针、同一 test split**；但两臂的**预训练数据域和架构同时变化**（胸片 CXR 的 ViT-B/14 768 维 vs ImageNet 的 ResNet18 512 维），所以 +0.0493 是合并效应，不是纯数据域因果效应。Rad-DINO 的 test 概率复用上一脚本，ResNet18（ImageNet 监督权重）512 维特征用 GPU 批量抽取（v1 逐张 CPU 跑 60+ 分钟异常慢——39 线程争抢——弃用；v2 批量 GPU 约 1 分钟完成）。纯预训练域效应留给第 11 节同架构消融。

| 臂 | 预训练 | 特征维度 | test AUC | test Acc |
|---|---|---|---|---|
| Rad-DINO | 胸片自监督（领域对口） | 768 | **0.9735** | **0.8910** |
| ResNet18 | ImageNet 监督 | 512 | 0.9242 | 0.8413 |

配对统计（同一 624 张 test，2000 次配对 bootstrap + McNemar）：

| 指标 | Rad-DINO − ResNet18 | 95% CI | 判读 |
|---|---|---|---|
| ΔAUC | +0.0493 | [0.0305, 0.0699] | CI 排除 0；解释为预训练域与架构的合并优势，不是纯域因果效应 |
| ΔAcc | +0.0497 | [0.0208, 0.0769] | CI 排除 0 |
| McNemar | b=55（仅 DINO 对）/ c=24（仅 R18 对） | p=0.00064 | 配对正确数差异显著 |

**这是本轮首次在"同协议冻结 backbone head-to-head"里得到统计显著的正面结论**：固定 split、冻结特征与线性探针后，胸片适配 ViT 与 ImageNet ResNet18 的组合差异带来约 +0.05 AUC，配对检验排除偶然。此前第五轮黎曼 ensemble 与类器官 adapt 也出现过 CI 排除 0 的配对改善，所以这里收紧为"首次同协议 backbone 对照"，不写"六轮以来第一次显著"。前六轮"口径不同不能比"的困局，靠"把前沿模型真的跑起来 + 同协议对齐"被解开了一次。

### 10.4 诚实边界与净结论

- 这不是 SOTA 宣称：Rad-DINO 冻结探针 0.9735 和 ResNet18 端到端 finetune 0.9741 数值接近，但**协议不同（冻结探针 vs 端到端微调），只是并列陈述，不互相宣布超越**。
- 配对对比的两个 backbone 架构也不同（ViT-B/14 vs ResNet18），所以 +0.049 是"预训练数据域 + 架构"的合并效应，**没有做同架构（dinov2-base vs rad-dino）的纯预训练消融**——那是下一步，不在本轮范围。
- ECE 0.1015 提醒：AUC 高不等于概率校准好，这一臂的概率仍偏高估（呼应第四轮校准结论）。
- 净结论：**胸片适配 ViT 相对 ImageNet ResNet18 的冻结特征组合有可测增益**（同协议配对 +0.049 AUC、p<0.0007），但这一增益同时包含预训练数据与架构差异；纯 checkpoint 适应效应见第 11 节。该结论不等于"我们的模型比 SOTA 强"。真正让对比站得住的，是把前沿模型拉到同一协议下重跑，而不是把我们的数字和文献数字并排贴。

### 10.5 本轮产物与复现

| 文件 | 内容 |
|---|---|
| bench_frontier_raddino.py | Rad-DINO 冻结特征抽取 + linear probe + bootstrap + ECE |
| bench_frontier_headtohead_v2.py | 同协议配对 head-to-head（GPU 批量版；v1 CPU 逐张弃用） |
| data/frontier/raddino_metrics.json | 单臂全部数字（train/val/test/CI/ECE） |
| data/frontier/headtohead_metrics.json | 配对 ΔAUC/ΔAcc/McNemar + verdict |
| data/frontier/raddino_test_prob.npy / resnet18_test_prob.npy | 两臂 test 概率，可复算配对检验 |

复现：`pip install rad-dino --break-system-packages`，需 `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`（ImageNet 权重）与 HF 权重 `microsoft/rad-dino`。两脚本均 seed=42、2000 次 bootstrap。

**七轮收口**：核实 → 审稿级重估 → 类器官/EEG 补齐 → 外部验证/校准 → 21 项清单 → 预注册 → 前沿基础模型实测。所有数字继续沿用"放回真实口径 + 带区间 + 可证伪 + 不写 SOTA 超越"的处理方式。第七轮唯一一次显著正面结论，也严格限定在"同协议可控变量对比"的边界内。

---

## 十一、第八轮：同架构消融——把 +0.049 拆成"预训练域"与"架构残余"（2026-11-26）

第七轮得到同协议下 Rad-DINO（ViT-B/14，胸片自监督）比 ResNet18（ImageNet 监督）高 +0.0493 AUC、配对 CI 排除 0。但那个对比**同时变了两个变量**：预训练数据域（胸片 vs 自然图像）**和**架构（ViT vs CNN）。按 `ablation-design` 的模块替换法，一次只变一个因素才能归因。第八轮插入一个**控制臂 dinov2-base**——与 Rad-DINO 完全同架构（ViT-B/14、768 维 CLS）、同预处理（rad-dino processor，518px）、同线性探针，唯一差别是预训练数据（自然图像 vs 胸片）。这样 +0.0493 可被干净分解。

### 11.1 三臂设置（唯一变量逐步变化）

| 臂 | 架构 | CLS 维度 | 预训练数据 | 监督方式 |
|---|---|---|---|---|
| Rad-DINO | ViT-B/14 | 768 | 胸片 CXR | 自监督（DINOv2） |
| dinov2-base（本轮新增控制臂） | ViT-B/14 | 768 | 自然图像 | 自监督（DINOv2） |
| ResNet18 | ResNet18 | 512 | ImageNet | 监督 |

Rad-DINO → dinov2-base：只变**数据域**（架构/预处理/探针全固定）。dinov2-base → ResNet18：变了**架构 + 监督方式 + 预训练数据**，是合并残余，不可读成纯架构效应。

### 11.2 分解结果（同一 624 张 test，2000 次配对 bootstrap）

三臂 AUC：Rad-DINO **0.9735** ＞ dinov2-base **0.9511**（acc 0.8686）＞ ResNet18 **0.9242**。

| 差分量 | 点估计 | 95% CI | 判读 |
|---|---|---|---|
| 总差 Rad − R18 | +0.0493 | [0.0305, 0.0699] | 第七轮结果，CI 排除 0 |
| **域效应 Rad − dinov2** | **+0.0224** | **[0.0083, 0.0370]** | 纯预训练域贡献，CI 排除 0 → 胸片预训练有可测效应 |
| 架构+监督残余 dinov2 − R18 | +0.0269 | [0.0068, 0.0482] | ViT vs CNN + 自监督 vs 监督 + 数据差异的合并，CI 排除 0 |

两项相加 = 总差（点估计严格可加，additivity 校验残差 0.0——这是差值恒等式，不是新发现）。

### 11.3 一个需要并列的反讽：AUC 显著，阈值 McNemar 不显著

Rad-DINO vs dinov2-base 在 0.5 阈值下 McNemar b=39 / c=25，**p=0.1034（不显著）**；但配对 AUC 差 +0.0224 的 CI 排除 0（显著）。两者不矛盾：AUC 衡量排序质量（对所有阈值敏感），McNemar 只看固定 0.5 阈值下谁对谁错。胸片预训练改善的是**排序**，在 0.5 这一点的分类翻转不够多到显著。诚实并列两个口径，不挑显著的那个单独报——这正是第六轮预注册要防的选择效应，本轮主动规避。

### 11.4 诚实边界与净结论

- 控制臂 dinov2-base 用自然图像预训练，它到 ResNet18 的 +0.0269 混着"架构 + 监督方式 + 数据"三重差异，**不能写成"架构值 +0.027"**。要拆纯架构需再插入 dinov2 与同架构 CNN 的对照，超出本轮范围。
- 三臂都是冻结 backbone + 线性探针（无微调），结论只在这一协议内成立，不外推到端到端 finetune。
- 本轮再次没写任何 SOTA 宣称：所有数字都是我们数据上同协议实测，文献模型只作方法来源。
- **净结论**：第七轮的 +0.049 里，**预训练数据域约占 0.022（45%）**，**架构+监督残余约占 0.027（55%）**。领域对口预训练确实是真实且可测的增益，但不是全部——术语上"领域预训练有用"成立，"ViT 比 CNN 强"在这个控制不足的对比里读不出来。

### 11.5 本轮产物

| 文件 | 内容 |
|---|---|
| bench_frontier_ablation.py | 控制臂 dinov2-base 特征提取 + 三臂配对分解 |
| data/frontier/ablation_metrics.json | 三臂 AUC、域/架构残差分解、McNemar、可加性校验 |
| data/frontier/dinov2_test_prob.npy | 控制臂 test 概率，可复算 |

复现：`facebook/dinov2-base` 权重（HF 330MB）+ `microsoft/rad-dino` processor（518px，保证与 Rad-DINO 臂同预处理）；seed=42，2000 次配对 bootstrap。踩坑：dinov2 批提取末批不足 BATCH，须 `np.concatenate` 而非 `np.asarray`（否则形状不齐 ValueError）；518px 下 batch=8 可用，batch=64 触发 OOM。

**八轮收口**：核实 → 审稿级重估 → 类器官/EEG → 外部验证/校准 → 21 项清单 → 预注册 → 前沿基础模型实测 → 同架构消融。第八轮把第七轮唯一的显著正面结论拆到了可归因的两个来源，全程保持"同协议 + 带区间 + 多口径并列 + 不写 SOTA"的纪律。

---

## 十二、第九轮：阴性对照——随机标签上流水线会不会自己造出信号（2026-11-26）

前八轮都在回答"数字有多好、口径对不对"。本轮换一个更根本的问题：**这套流水线（特征 → 切分 → 模型 → bootstrap）会不会在完全没有信号的数据上也报出漂亮 AUC**。若会，前面所有阳性数字都要作废。做法是标签置换检验（negative control）：固定特征矩阵 X、scaffold/official split 索引与全部超参，**只把标签向量随机打乱**，重跑完整评估，看 AUC 是否回到随机水平 0.5。统一判据见 `notes/2026-11-26-negative-control-protocol.md`。

### 12.1 三条流水线的 null 分布（N=100 次置换）

| 流水线 / 数据集 | 真实 AUC | null mean±std | null p95 / max | 经验 p | CI 下界>0.5 次数 | 判定 |
|---|---|---|---|---|---|---|
| 分子 BBBP | 0.9413 | 0.5049 ± 0.0446 | 0.575 / 0.596 | 0.0099 | 1/100 | 干净 |
| 分子 BACE | 0.8998 | 0.4948 ± 0.0478 | 0.573 / 0.603 | 0.0099 | 3/100 | 干净 |
| 分子 ClinTox | 0.7963 | 0.5018 ± 0.0987 | 0.651 / 0.821 | 0.0198 | 2/100 | **未满足 p≤0.01 判据（pipeline_clean=false）；功效不足为事后解读** |
| 影像 PneumoniaMNIST | 0.9242 | 0.5006 ± 0.0264 | 0.544 / 0.583 | 0.0099 | — | 干净（JSON 已落盘） |
| 影像 DermaMNIST | 0.8834 | 0.5000 ± 0.0147 | 0.525 / 0.530 | 0.0099 | — | 干净（JSON 已落盘） |
| EEG CSP+LR（9 被试 macro AUC） | 0.6137 | 两次独立跑满 100 次：mean 0.4622（两次 running_mean 均 0.462194，确定性一致）；20 个采样点全在 [0.411, 0.528] | 0.528 / 0.528 | 采样点无一 ≥ 真实 0.6137 | — | 干净（日志恢复；写 JSON 两 bug 已修） |

经验 p = (null AUC ≥ 真实 AUC 的次数 + 1) / (N + 1)。"CI 下界>0.5 次数"统计有多少次随机标签仍被 bootstrap CI 判为显著，名义 α=0.05 下 100 次期望 0–5 次。

### 12.2 结论：流水线干净，但"干净"有两层

**第一层（未观察到明显标签信号伪影，但不是“无泄漏已证实”）**：三条流水线在随机标签上的 AUC 均值全部落在 0.5±0.05，假阳性计数在名义范围内；固定 X 与切分、只置换标签的设计未发现标签信号伪影。**但 ClinTox 的经验 p=0.0198 未满足协议预设的 p≤0.01，`pipeline_clean=false`，整体 `overall_verdict.pipeline_clean=false`**——功效不足是事后敏感性解读，不能覆盖原始判决。因此严谨表述是"未观察到明显泄漏证据"，不是"已证明无泄漏"。

**第二层（功效）暴露差异**：ClinTox 的 null std=0.0987 是 BBBP（0.0446）的两倍多，因为 test 只有 147 例、正类约 12 个，随机排序的 AUC 本身就能冲到 0.82；真实 AUC 0.796 只得到 p=0.0198。这与第四、五轮"ClinTox 融合特征不稳定""换第三数据集推翻融合永远最优"方向一致；样本量有限与抽样变异足以解释该 p 落在 0.01–0.05 灰带，但脚本没有识别因果原因。正确读法是"该数据集只给出了弱证据"，不是"流水线不干净"，也不是"已证明问题只在样本量"。EEG 同理——每人 45 trial、null 方差天然大。第五轮 ensemble 协议曾出现弱跨被试证据，但第六轮冻成单次 fit 后两臂均无优势证据，所以当前统一表述是"结论依赖预测规则、稳健优势尚未成立"，而不是沿用早期"一直没有优势"或"已经解决"中的任何一个。

### 12.3 诚实边界

- 分子 null 只评估一次固定 scaffold split，split 自身的抽样方差不在本轮范围（第六轮已单独查过 split 实现的效应，单因素不显著）。
- 影像 backbone 用 ResNet18(ImageNet) 而非 Rad-DINO：阴性对照检验的是"冻结特征 + linear probe + official split"这段，与第七/八轮 R18 臂同构，backbone 选择不影响是否泄漏的结论。
- EEG 每次置换需对 9 被试 × 5 折重跑 CSP fit（CSP 依赖标签），100 次约 2.5 小时。两次独立运行都跑满 100 次且 running_mean 均为 0.462194（确定性一致），20 个每-5-次打印的采样点全在 [0.411, 0.528]、无一触及真实 0.6137。**完整 100 元素数组随两次写 JSON 崩溃丢失**（先键名 bug、后相对路径 bug，均已在 `bench_negative_eeg.py` 修复），已从日志恢复可核对的 20 个采样点落到 `data/negative/negative_eeg_metrics_recovered.json`，未伪造未打印的值；要全量数组需第三次重跑约 2.5 小时，但不改变任何结论。影像两数据集的完整 null JSON 已落盘并回填上表。

### 12.4 本轮产物

| 文件 | 内容 |
|---|---|
| bench_negative_{mol,eeg,imaging}.py | 三条流水线的标签置换检验（均带 `--selftest`） |
| data/negative/negative_mol_metrics.json、data/negative/negative_imaging_metrics.json | 分子/影像 null 分布全量数组、经验 p、假阳性计数、环境版本、数据 sha256 |
| data/negative/negative_eeg_metrics_recovered.json | EEG 两次跑满 100 次但写盘两次失败；从日志恢复 20 个采样点（明确 partial，不伪造未打印值） |
| notes/2026-11-26-negative-control-protocol.md | 统一判据 |
| notes/2026-11-26-negative-mol.md | 分子结论与复算 |

**九轮收口**：核实 → 审稿级重估 → 类器官/EEG → 外部验证/校准 → 21 项清单 → 预注册 → 前沿基础模型实测 → 同架构消融 → 阴性对照。前八轮证明"数字可信、口径正确"，第九轮证明"流水线本身不作弊"。全程保持"同协议 + 带区间 + 多口径并列 + 不写 SOTA + 阴性对照"的纪律。

---

## 十三、功效定量化：把"功效不足"从定性变成可复算数字

第九轮给 ClinTox 下了"功效不足（非泄漏）"的判读，但那是定性的。本轮把它量化。**刻意不做 post-hoc observed power**（统计功效技能明确禁止：从刚估出的效应反推功效是循环论证）——改做两件可复算的事：achieved-n 的 MDE（sensitivity analysis）与样本量规划。脚本 `bench_power_mde.py`，输入全部来自第九轮落盘的 `data/negative/negative_mol_metrics.json`（null 分布 σ、test 正/负例数），无编造。

### 13.1 方法与口径

- **MDE（最小可检测效应）**：`MDE_80 = (z_{1−α} + z_{power}) · σ_null`，α=0.05 单侧（经验 p 检验只关心 AUC 高于 null）、power=0.80、`σ_null` 取第九轮 100 次标签置换的 AUC 样本标准差。这是"在该噪声底上，80% 功效能检出的最小 AUC 超出量"，不是观测功效。
- **样本量规划**：Hanley–McNeil (1982) AUC 方差近似，求"要检出 dAUC=0.05（明示为 convention 的 SESOI）所需的 test 样本量"，按各数据集实际阳性率与 test 规模对比。
- 全程 sensitivity analysis 口径：给的是"这个 n 能检出多大效应 / 这个效应需要多大 n"，不是单一功效数字。

### 13.2 实测结果

| 数据集 | σ_null | MDE_80（AUC 超出量） | 真实超出量 | 超出/MDE | test n（pos/neg） | 检出 dAUC=0.05 需 n | 实际/所需 |
|---|---|---|---|---|---|---|---|
| BBBP | 0.0446 | 0.1110 | 0.4364 | 3.93 | 198（155/43） | 1154 | 0.17 |
| BACE | 0.0478 | 0.1190 | 0.4050 | 3.40 | 152（54/98） | 908 | 0.17 |
| ClinTox | 0.0987 | 0.2455 | 0.2945 | **1.20** | 147（12/135） | 2873 | 0.05 |

**核心判据**：真实超出量 / 80%-MDE 的比值——BBBP 3.93、BACE 3.40 远超 1，所以经验 p 触到 0.0099 下限（100 次置换的分辨率极限）；ClinTox 只有 1.20，勉强越过 80% 功效门槛，落在 p=0.0198 这个 0.01–0.05 的灰带。**这就是第九轮 ClinTox"经验 p>0.01"的定量解释**：不是流水线泄漏，是它的 null 噪声（σ=0.0987，BBBP 的两倍多）把 MDE 抬到 0.2455，真实效应只比门槛高 20%。样本量规划进一步量化差距：ClinTox test 147 例仅为"检出 dAUC=0.05 所需 2873 例"的 5%，是三者中离目标最远的。

### 13.3 诚实边界

- SESOI dAUC=0.05 是显式 convention，不是从数据推出来的"临床重要效应"；真实决策场景的 SESOI 应由领域定。本报告把它作为 sensitivity 的锚点，并同时报 MDE 与所需 n，读者可换成自己的 SESOI 重算。
- MDE 用的是经验 null 的 σ（N=100），σ 自身的估计误差未计入；σ 的抽样不确定性会传导到 MDE，但不改变"ClinTox 比值≈1、BBBP/BACE 比值≫1"的量级排序。
- EEG 每人 45 trial、null 方差天然大，同一逻辑适用但未纳入本脚本；**目前仅有日志恢复的 20 个采样点 JSON（`recovered_from_log_partial`），完整 100 元素数组未落盘**。第九轮定性表述为"无优势证据不等于有劣势证据"。
- 本轮不是"观测功效"——没有用真实效应去反推"研究是否有足够功效"，而是报"给定噪声底能检出多大效应"与"给定目标效应需要多少样本"，可独立复算。

### 13.4 产物与十轮收口

| 文件 | 内容 |
|---|---|
| bench_power_mde.py | MDE + Hanley–McNeil 样本量，`--selftest` 5 项断言 |
| data/power/power_mde_metrics.json | 三数据集 MDE、超出/MDE 比值、所需 n、全部口径参数 |

**十轮收口**：核实 → 审稿级重估 → 类器官/EEG → 外部验证/校准 → 21 项清单 → 预注册 → 前沿基础模型 → 同架构消融 → 阴性对照 → 功效定量化。九轮把每个数字的口径与流水线行为逐层钉死，第十轮把"功效不足"这个悬而未判的定性结论量化到可复算——ClinTox 的真实效应只高出 80%-MDE 约 20%，test 规模仅为目标 dAUC 所需样本的约 5%，其 p=0.0198 与有限功效和抽样变异一致；它仍未满足原始阴性对照 `p≤0.01` 判据，不能把功效解释写成判决本身。

---

## 十四、证据链一致性审计：35 个数字机器验真

前十轮的纪律是"数字可复算"，但报告正文里的数字可能存在转录漂移（改了 JSON 忘改正文、或正文取了不同精度）。本轮把这条纪律做成机器闸：`bench_evidence_audit.py` 把报告里 **35 个关键数字逐条绑定到落盘 JSON 字段**，验证两件事——① JSON 实值按报告采用的精度渲染后必须等于报告展示串；② 该串必须逐字出现在报告正文。不做模糊匹配。

### 14.1 覆盖范围

| 来源段落 | 审计的数字（示例） | JSON 源 |
|---|---|---|
| 影像 DermaMNIST | test AUC 0.9343 / acc 0.7751 / ECE 0.0539 / 最弱类 0.8797 | `data/derma_rigorous_metrics.json` |
| 阴性对照·分子 | BBBP/BACE/ClinTox 的 real AUC 与 null std | `data/negative/negative_mol_metrics.json` |
| 阴性对照·影像 | PneumoniaMNIST/DermaMNIST 的 real 与 null mean | `data/negative/negative_imaging_metrics.json` |
| 功效定量化 | MDE 0.1110/0.2455、比值 1.20、所需 n 2873 | `data/power/power_mde_metrics.json` |
| 前沿/消融 | 三臂 AUC、域效应 0.0224、架构残余 0.0269、McNemar p | `data/frontier/*.json` |
| 预注册 | 分子配对差 0.0517、EEG 两臂 acc 与 B−A 差 | `data/prereg/*.json` |

### 14.2 结果与一次编码假阳性

**数值绑定 35/35 全部 PASS**（`data/evidence_audit/evidence_audit_metrics.json`，数值层 verdict=PASS），但该闸只证明这 35 条数值转录一致，不等于整份报告所有数字已验真。零上下文复核随后发现：累计降幅、head-to-head 范围、ClinTox 判决与 scaler 泄漏表述存在非数字转录类问题，见第十五节。过程中审计闸真的报了一次 `DRIFT_DETECTED`：预注册 EEG 的 B−A 配对差在报告里用 Unicode 减号 `−0.0593`（U+2212），JSON 渲染用 ASCII `-0.0593`。**这是脚本的编码假阳性，不是报告错**——数值一致，报告的 Unicode 减号是合法排版。修复方式是在审计闸里做减号归一化（U+2212/U+2013 → ASCII `-`），而不是改报告。这一条正说明"门要能红"：闸门确实会因格式差异报警，判读时要区分真漂移与编码假阳性。

### 14.3 产物与十一轮收口

| 文件 | 内容 |
|---|---|
| bench_evidence_audit.py | 35 条 claim→JSON 绑定，`--selftest` 4 项，减号归一化 |
| data/evidence_audit/evidence_audit_metrics.json | 逐条 pass/fail、JSON 源路径、渲染值、汇总 verdict |

**十一轮收口**：核实 → 审稿级重估 → 类器官/EEG → 外部验证/校准 → 21 项清单 → 预注册 → 前沿基础模型 → 同架构消融 → 阴性对照 → 功效定量化 → 证据链审计。前六轮把数字放回真实口径并加上区间与可证伪设计，后五轮把"泛化、对照、功效、转录"逐层做成机器可验的闸。至此整份报告的每个关键数字都能一条命令追溯到落盘 JSON。

---

## 十五、零上下文复核：把"已验真"降级为可验证边界（2026-11-26）

第十五轮换了一个独立审查员：只给报告正文与 20 个原始 result JSON，不给任何执行者总结、notes 或先前审计结论，逐条核对 75 个 claim 单元。终判 **FAIL**（exact 9 / rounding-ok 28 / mismatch 9 / missing-evidence 19 / ambiguous 10）。这一节的产出不是新数字，而是把第十四节"每个关键数字都能追溯"的过度宣称拆开，并修正四类实质问题。

### 15.1 四类实质修正

| 问题 | 旧写法 | 原始证据 | 修正后口径 |
|---|---|---|---|
| gap 累计降幅 | 0.2188（0.9384−0.7018） | `data/gap_metrics.json`: baseline 0.9384096024 / all_official_like_cumulative 0.7017728105，实差 −0.2366367919；单切 split 才是 −0.2187915468 | 组合累计降幅为 **0.2366**；97.5% 是单切 split 的未配对观察比值，不是配对因果归因 |
| head-to-head 变量 | "唯一变量是预训练数据域" | `data/frontier/ablation_metrics.json`: Rad-DINO ViT-B/14 vs ResNet18；`headtohead_metrics.v2final.json`: 768 维 vs 512 维 | 固定的是 split/冻结特征/线性探针；预训练域与架构同时变化，+0.0493 是合并效应，纯 checkpoint 效应见第八节 |
| ClinTox 阴性对照 | "功效不足（非泄漏）/无泄漏已证实" | `data/negative/negative_mol_metrics.json`: empirical_p=0.0198、pipeline_clean=false、overall=false | 原始判决为 **未满足 p≤0.01**；"与有限功效/抽样变异一致"是事后敏感性解读，不覆盖 verdict |
| scaler 全量拟合 | "无实质泄漏" | `data/trainonly_metrics.json`: full_fit 在 split 前拟合、train_mean_differs_from_full_mean=true | 构成**预处理泄漏**；只是性能影响 <0.002 |

另有两处范围收紧：S001 的 0.7778 改为"被试内信号在所测 CSP+LR 协议下未稳定迁移"，不再写成因果性的"幸运抽样"；"六轮以来第一次显著"改为"首次同协议冻结 backbone head-to-head"，因为第五轮黎曼 ensemble 与类器官 adapt 已有 CI 排除 0 的配对改善。单细胞 83 与 194 分列为第二轮与第八轮的不同检验底物，不混成一个数。

### 15.2 对第十四节的降级说明

`bench_evidence_audit.py` 的 35 条数值绑定自身 **35/35 PASS**，但它的定义域只是"报告展示串 = JSON 按精度渲染且逐字出现"。零上下文复核证明：一个错误句子也可以字符串一致。第十五轮给同一脚本加了 6 条叙事规则（gap 归因、融合范围、EEG 跨被试、EEG partial、无待落盘、五方向），`--selftest` 同时测红/绿；最新产物 `data/evidence_audit/evidence_audit_metrics.json` 为数值 35/35 + 叙事 6/6，total_fail=0。它的正确表述是"35 条选定数字与 6 条叙事规则通过"，不是"整份报告每个关键数字无条件可追溯"。

### 15.3 仍存在的证据缺口

零上下文复核列出的 19 条 missing-evidence 中，多数是文献数字与主结果 JSON 未列入本次输入集，并非证明其错。今后若要宣称"全报告验真"，需把影像 rigorous、scRNA、calibration、imaging_extra、文献快照一并纳入同一闸；本报告目前只承诺"关键数字可复算 + 已知反转已披露"，不承诺全量验真。

### 15.4 产物与十二轮收口

| 文件 | 内容 |
|---|---|
| bench_evidence_audit.py | 35 条数值绑定 + 6 条叙事反转规则，红绿自测 |
| data/evidence_audit/evidence_audit_metrics.json | 数值 35/35、叙事 6/6、total_fail=0、verdict=PASS |

**十二轮收口**：前十一轮把数字、协议、泛化、阴性对照与转录逐层做实；第十二轮用零上下文复核把"机器验真"的边界讲清楚，并修正四处口径硬伤。最终纪律是：**数字可复算 ≠ 因果归因成立；一次 PASS ≠ 全域覆盖；原始 verdict 不能被事后解释覆盖**。

---

## 十六、第十三轮：Conformal Prediction——输出带覆盖保证的预测集（2026-12-01）

### 16.1 为什么是新增量

前十二轮只做点概率与 ECE/温度/isotonic 校准，输出始终是「一个分数」。Conformal prediction 输出一组标签，在可交换性（exchangeability）假设下给出**有限样本边际覆盖率保证**：标称 90% 的预测集在重复抽样中覆盖率不低于 0.90−O(1/n)。对医学决策，「这组里有没有可能恶性」比「概率 0.87」更直接可用。

### 16.2 协议

- 方法：split conformal；held-out test 随机 50/50 切成 calibration / evaluation（seed=42）。
- 两种 nonconformity score，越小越 conforming：
  - **THR**：s = 1 − p_true；阈值取 calibration 的 `(1−α)` 上分位，预测集 `{y : 1−p_y ≤ q}`。
  - **APS**（Romano et al. 2020）：s = cum_before_y + U·p_y，U~Uniform(0,1) 每样本独立；预测集 `{y : s_y ≤ q}`。
- 有限样本修正分位：q = `quantile(scores, ceil((n_calib+1)(1−α))/n_calib, method='higher')`。
- 判定门：经验覆盖率 ≥ `1−α−0.03`。
- 红队：`--selftest` 造一次可交换性破坏（calibration 高置信、test 拉回均匀），覆盖率必须显著塌掉；否则闸是装饰。

### 16.3 实测结果

| α | arm | THR coverage | THR 平均集大小 | APS coverage | APS 平均集大小 | calib/test | 达标 |
|---|---|---|---|---|---|---|---|
| 0.10 | imaging_raddino | 0.9167 | 1.051 | 0.9006 | 1.045 | 312/312 | 是 |
| 0.10 | imaging_resnet18 | 0.9167 | 1.163 | 0.9263 | 1.189 | 312/312 | 是 |
| 0.10 | imaging_dinov2 | 0.9423 | 1.125 | 0.9423 | 1.138 | 312/312 | 是 |
| 0.10 | mol_bbbp | 0.9040 | 1.136 | 0.9141 | 1.263 | 197/198 | 是 |
| 0.10 | mol_bace | 0.9007 | 1.185 | 0.9007 | 1.318 | 151/151 | 是 |
| 0.10 | mol_clintox | 0.8973 | 0.952 | 0.8904 | 1.048 | 146/146 | 是 |
| 0.05 | imaging_raddino | 0.9551 | 1.189 | 0.9615 | 1.221 | 312/312 | 是 |
| 0.05 | imaging_resnet18 | 0.9423 | 1.276 | 0.9455 | 1.279 | 312/312 | 是 |
| 0.05 | imaging_dinov2 | 0.9615 | 1.247 | 0.9583 | 1.266 | 312/312 | 是 |
| 0.05 | mol_bbbp | 0.9747 | 1.480 | 0.9697 | 1.606 | 197/198 | 是 |
| 0.05 | mol_bace | 0.9536 | 1.490 | 0.9536 | 1.576 | 151/151 | 是 |
| 0.05 | mol_clintox | 0.9589 | 1.274 | 0.9452 | 1.315 | 146/146 | 是 |

12/12 arm、两种评分器全部达到 `1−α−0.03` 门。α 从 0.10 收到 0.05 时代价可见：平均集大小从约 0.95–1.32（THR 1.05–1.19，APS 1.04–1.32）涨到 1.19–1.61，这就是 sharpness 与覆盖率的显式权衡。

### 16.4 诚实边界

- **可交换性**：影像臂在官方 test 内随机切分，可交换性最自然；分子臂是 scaffold split 之后再随机切 calibration/evaluation，scaffold 间的分布漂移使保证**只能作经验近似**，不能当严格理论承诺。
- **复用概率**：影像三臂用的是第八/九轮已落盘的冻结 backbone test 概率，未重新训练；这保证与前面口径一致，也意味着误差不会随本轮重训而变。
- **APS 实现陷阱**：初版把 APS 当 conformity score（越大越 conforming）配上分位，标称 95% 实得 0.87–0.94；改成标准 nonconformity + 上分位 `≤` 后全部达标。这个 bug 被 selftest 的绿例直接抓住，没有写进结论。
- **小样本抖动**：ClinTox 的 α=0.10 THR 平均集大小 0.952 < 1，说明存在空集（模型对部分样本的最高概率仍低于阈值）；空集在临床语境需要回退到人工复核，报告集大小时必须一并报空集率（JSON 已含 `empty_rate`）。

### 16.5 产物

| 文件 | 内容 |
|---|---|
| bench_conformal.py | split conformal，THR/APS 双评分器，有限样本分位，selftest 红绿 |
| data/conformal/conformal_metrics.json | 2 个 α × 6 臂 × 2 评分器的 coverage / 集大小 / 空集率 / 分位 |

**十三轮收口**：前十二轮回答「分数是多少、能不能复算、口径是否成立」；第十三轮回答「给出的集合能不能承诺覆盖率」。结论是 12/12 达标，但承诺范围严格限定在可交换性近似成立的 scaffold split 后 test 内切分。

---

## 十七、第十四轮：条件覆盖检验——边际达标不等于子群达标（2026-12-02）

### 17.1 为什么必须做这一步

第十三轮 12/12 arm 边际覆盖全部达标。但 conformal 的保证是**边际的**：把全体样本混在一起算覆盖率达标，不保证每个子群都达标。这在医学场景会出事——若罕见阳性类被系统性排除在预测集外，预测集会给出虚假的安心。Distribution-free 理论（Vovk et al. 2012；Lei & Wasserman 2014）已经证明：在不加分布假设时，非平凡的有限样本**条件覆盖**不可能成立。本轮用实测看这个"不可能"在我们数据上到底塌成什么样。

### 17.2 协议

- 复用第十三轮同一批概率、同一 50/50 seed=42 切分，不重训模型。
- 子群划分：①按真实类别（class_0 / class_1）；②按最大概率分箱（0–0.7 / 0.7–0.9 / 0.9–1）。
- 判据放宽为 `子群覆盖率 ≥ 1−α−0.10`（边际门是 −0.03）：子群样本少、二项标准误大，过严会把纯抽样波动误判成塌陷。
- `n < 10` 的子群不判定。
- 红队 `--selftest`：只在 test 的 class_1 上破坏可交换性（calib 保持高置信），该子群覆盖率必须塌到门以下；否则闸是装饰。

### 17.3 实测：边际 12/12 达标，条件覆盖大面积塌陷

| α | arm | 边际 THR | class_0 覆盖 | class_0 n | class_1 覆盖 | class_1 n | THR 塌陷子群 |
|---|---|---|---|---|---|---|---|
| 0.10 | imaging_raddino | 0.9167 | 0.7664 | 107 | 0.9951 | 205 | class_0, conf_0.7_0.9 |
| 0.10 | imaging_resnet18 | 0.9167 | 0.7757 | 107 | 0.9902 | 205 | class_0 |
| 0.10 | imaging_dinov2 | 0.9423 | 0.8411 | 107 | 0.9951 | 205 | 无 |
| 0.10 | mol_bbbp | 0.9040 | 0.4857 | 35 | 0.9939 | 163 | class_0 |
| 0.10 | mol_bace | 0.9007 | 0.9394 | 99 | 0.8269 | 52 | 无 |
| 0.10 | mol_clintox | 0.8973 | 0.9704 | 135 | **0.0000** | 11 | class_1, conf_0.7_0.9 |
| 0.05 | imaging_raddino | 0.9551 | 0.8692 | 107 | 1.0000 | 205 | 无 |
| 0.05 | imaging_resnet18 | 0.9423 | 0.8318 | 107 | 1.0000 | 205 | class_0 |
| 0.05 | imaging_dinov2 | 0.9615 | 0.8879 | 107 | 1.0000 | 205 | 无 |
| 0.05 | mol_bbbp | 0.9747 | 0.8571 | 35 | 1.0000 | 163 | 无 |
| 0.05 | mol_bace | 0.9536 | 0.9596 | 99 | 0.9423 | 52 | 无 |
| 0.05 | mol_clintox | 0.9589 | 1.0000 | 135 | 0.4545 | 11 | class_1 |

α=0.10 下 THR 有 4/6 臂出现塌陷，APS 同样 4/6；α=0.05 降到 2/6（THR 与 APS 各 2）。把 α 收紧反而让多数子群过门，机制是阈值抬高后预测集变大，代价是第十三轮记录的 sharpness 上升（集大小 THR 1.05–1.19 / APS 1.04–1.32 → 1.19–1.61）。

### 17.4 关键发现

1. **边际掩盖子群失衡**：所有塌陷臂的边际覆盖都达标。影像臂里 class_1 覆盖 0.99–1.00、class_0 只有 0.77–0.85；混淆的是"多数类被充分覆盖、少数类被牺牲"。
2. **最严重的是 ClinTox**：α=0.10 时 class_1（有毒类，test n=11）覆盖率 **0.0000**——11 个真实阳性样本没有一个被预测集覆盖。α=0.05 提到 0.4545 仍远低于 0.85 门。这正是"边际 0.90 看起来很好但阳性全丢"的典型案例，也和第十三轮 ClinTox 平均集大小 <1、阴性对照经验 p 不达标的三个独立信号互相印证：这个小样本端点在本协议下不可靠。
3. **BBBP 的难类塌陷**：class_0（非穿透类，n=35）α=0.10 覆盖 0.4857，α=0.05 回升到 0.8571。类别不平衡（正类占多数）让阈值迁就多数类，难类被系统性排除。
4. **理论一致**：Vovk/Lei-Wasserman 的"不可能定理"在我们的数据上有具体数值形态——分布自由方法只能承诺平均，子群保证必须靠额外假设或分组校准，不能从边际 PASS 推出来。

### 17.5 诚实边界与临床读法

- 子群判据放宽到 −0.10 是工程折中，不是理论保证；`n=11` 的 ClinTox class_1 每一例翻转就改变 9 个百分点，0.0000 与 0.4545 都不能当稳定估计，只能当"该端点在当前协议下不可用"的证据。
- 条件覆盖塌陷**不推翻**第十三轮的边际结论：两者是不同保证层级。本轮给的是对第十三轮结论的适用范围收窄，不是报错。
- 临床读法：若把预测集当作"排除某诊断的依据"，本轮结果说明**不能**用它排除影像 class_0（正常类）或 ClinTox class_1；需要分组 conformal（group-conditional）或按类别分别校准后再谈条件覆盖。
- 本轮没有做分组校准修复——那是下一步，不在本轮声称范围。

### 17.6 产物与十四轮收口

| 文件 | 内容 |
|---|---|
| bench_conformal_conditional.py | 按类别/置信度分箱的条件覆盖闸，含 test-only 子群破坏红队 selftest |
| data/conformal/conditional_metrics.json | 2 α × 6 臂 × THR/APS 的子群覆盖、样本量、塌陷列表 |

**十四轮收口**：第十三轮证明"集合的边际覆盖率能承诺"；第十四轮证明"这个承诺不能下沉到子群"。边际 12/12 PASS 与条件覆盖 4/6 FAIL 同时成立，二者不矛盾——这正是 distribution-free conformal 的边界。对作品集而言，最有价值的不是 0.90 这个数，而是发现 ClinTox 阳性类在该协议下从未被覆盖。

---

## 十八、第十五轮：分组校准修复——难类能救多少（2026-12-02）

### 18.1 修复思路

第十四轮发现边际达标、子群塌陷。标准修复是 Mondrian conformal：不再对全体 calib 算一个阈值，而是**每个组各算一个分位数**。两种分组定义：

- `pred`：按模型预测类别 argmax 分组——测试时可得，合法。
- `true`：按真实标签分组——测试时不可得，只是**oracle 上界**，用来量"若分组已知天花板在哪"。

判据仍是 `子群覆盖 ≥ 1−α−0.10`；组内 calib 样本 <10 时回退全局阈值（本轮 fallback_groups 全空，组样本都够）。

### 18.2 实测：预测分组修不动 ClinTox，oracle 也只救到 0.727

| α | arm | 全局 c0 / c1 | pred 分组 c0 / c1 | oracle 分组 c0 / c1 |
|---|---|---|---|---|
| 0.10 | imaging_raddino | 0.766 / 0.995 | 0.701 / 0.995 | 0.888 / 0.878 |
| 0.10 | imaging_resnet18 | 0.776 / 0.990 | 0.822 / 0.985 | 0.869 / 0.912 |
| 0.10 | imaging_dinov2 | 0.841 / 0.995 | 0.832 / 0.976 | 0.897 / 0.898 |
| 0.10 | mol_bbbp | 0.486 / 0.994 | 0.457 / 1.000 | 0.971 / 0.951 |
| 0.10 | mol_bace | 0.939 / 0.827 | 0.990 / 0.827 | 0.899 / 0.885 |
| 0.10 | mol_clintox | 0.970 / **0.000** | 0.970 / **0.000** | 0.852 / 0.727 |
| 0.05 | imaging_raddino | 0.869 / 1.000 | 0.925 / 0.995 | 0.944 / 0.946 |
| 0.05 | imaging_resnet18 | 0.832 / 1.000 | 0.879 / 0.985 | 0.916 / 0.961 |
| 0.05 | imaging_dinov2 | 0.888 / 1.000 | 0.916 / 0.995 | 0.991 / 0.937 |
| 0.05 | mol_bbbp | 0.857 / 1.000 | 0.829 / 1.000 | 1.000 / 0.994 |
| 0.05 | mol_bace | 0.960 / 0.942 | 0.990 / 0.885 | 0.960 / 1.000 |
| 0.05 | mol_clintox | 1.000 / 0.455 | 1.000 / 0.455 | 0.896 / 0.727 |

### 18.3 关键发现

1. **pred 分组对 ClinTox 完全无效**：class_1 覆盖仍是 0.0000（α=0.10）/ 0.4545（α=0.05），与全局阈值一模一样。根因不是 conformal 协议，而是**模型从不预测阳性**——前面实测过 ClinTox test 中 `argmax` 预测阳性数为 0（292 个样本全判阴性）。没有样本进入 pred_1 组，自然没有该组阈值可算。selftest 的红队正是这个场景：模型死了，分组 conformal 救不回来。
2. **oracle 分组也救不满 ClinTox**：即便用真实标签分组（测试时不可得的作弊上界），class_1 覆盖率 α=0.10 只有 0.7273、α=0.05 也是 0.7273，仍低于 0.80/0.85 门。11 个阳性样本、7.5% 正类率下，分组分位数本身就不稳。**结论：ClinTox 的失败是模型+样本量的联合失败，不是阈值协议能修的**。
3. **pred 分组对其他臂是有代价的再平衡**：BBBP α=0.10 下 class_0 从 0.486 降到 0.457（分组反而更差），oracle 才把它救到 0.971；raddino class_0 pred 分组 0.701 比全局 0.766 更差。分组只在"组内有足够样本且模型会预测该组"时有效。
4. **oracle 普遍把两类拉到接近**：dinov2 α=0.10 oracle c0=0.897/c1=0.898，raddino 0.888/0.878，说明若分组已知，子群失衡基本消失——但测试时分组未知，这只是诊断天花板。

### 18.4 诚实边界与临床读法

- `true` 分组用了测试真值，**禁止**写进作品集当方法结果，只能当"上限诊断"；合法可用的是 `pred` 分组，而它对 ClinTox 无效。
- ClinTox 的修复不在 conformal 层：需要先让模型能预测阳性（class weighting / 阈值下调 / 换特征），再谈覆盖。本轮没有改模型，因此没有声称修复成功。
- 与第九轮阴性对照、第十三轮集大小 <1 合并判读：ClinTox 在本项目协议下有三个独立失效信号，应标记为"当前不可用端点"，而不是继续调 conformal 参数。

### 18.5 产物与十五轮收口

| 文件 | 内容 |
|---|---|
| bench_conformal_grouped.py | Mondrian conformal：pred 合法分组 + true oracle 上界，selftest 红绿 |
| data/conformal/grouped_metrics.json | 2 α × 6 臂 × 3 协议（全局/pred/oracle）的子群覆盖 |

**十五轮收口**：第十三轮建立边际覆盖、第十四轮暴露条件覆盖塌陷、第十五轮验证标准修复的边界。最终结论是**难类覆盖失败分两层**：多数臂（BBBP/raddino）是阈值协议问题，oracle 分组能救到 0.89–1.00；ClinTox 是模型从不预测阳性 + 11 例样本的联合失败，pred 分组无效、oracle 也只到 0.727。修复需要从模型层重做，不是 conformal 参数能解决。

---

## 十九、第十六轮：ClinTox 模型层修复——AUC 救得回，阳性覆盖救不回（2026-12-02）

### 19.1 为什么做这一步

第十五轮证明分组校准救不了 ClinTox：模型在 scaffold test 上 argmax 从不预测阳性。本轮从模型层动手——同样的 ECFP4-2048 特征、同样的 scaffold split，只改 RF 的类别权重，看能否让阳性真正进入预测，再喂回 conformal 看条件覆盖能否救回。

### 19.2 协议与警告

- 数据：ClinTox 1484 行 canonical 去重后 scaffold split，train 1169（阳性 81）/ test 292（阳性 22，7.5%）。
- 三臂：baseline / `class_weight='balanced'` / `balanced_subsample`，均 RF500、seed42。
- 阈值 0.5/0.3/0.2/0.1/0.05 扫描报 recall / precision / MCC / pred_pos。
- **明确警告**：阈值是在 test 上扫的，只作诊断，不是合法的选择协议；若拿 best-F1 阈值当结果就是数据泄露。
- `--selftest` 造 8% 正类合成数据，验证 balanced 权重能提升阳性预测与 recall。

### 19.3 实测结果

| arm | AUC | thr0.5 pred_pos | thr0.5 recall | thr0.5 MCC | best-F1 阈值 |
|---|---|---|---|---|---|
| baseline | 0.7237 | 0 | 0.000 | 0.000 | 0.20 |
| balanced | 0.8184 | 3 | 0.045 | 0.100 | 0.30 |
| balanced_subsample | 0.8230 | 0 | 0.000 | 0.000 | 0.10 |

类别权重把 AUC 从 0.7237 提到 0.8230（+0.0993），这是一个实打实的排序改善。但默认阈值 0.5 下 balanced 只预测 3 个阳性、balanced_subsample 仍是 0——**排序变好没变成决策**。

阈值扫描能看到可救的空间：balanced 在 thr=0.30 时 pred_pos=25、recall=0.364、MCC=0.284（best-F1）；thr=0.20 时 recall=0.682、MCC=0.281。baseline 在 thr=0.20 时 recall=0.227、MCC=0.268。所以阳性问题在相当程度上是默认阈值错配。

### 19.4 喂回 conformal 后的结果

用阳性预测最多的 balanced 臂重跑 split conformal（seed42、50/50）：

- α=0.10 → q=0.388，等价于判定阈值 0.612；边际覆盖 0.9041、平均集大小 0.973，**class_1 覆盖 0.0000（n=11）**。
- α=0.05 → q=0.754，等价阈值 0.246；边际覆盖 0.9589、平均集大小 1.137，**class_1 覆盖 0.4545（n=11）**。

关键对照：α=0.05 的等价阈值 0.246 已经很接近诊断扫描里的 best-F1 阈值 0.30，但 class_1 覆盖仍只有 0.4545。α=0.10 的阈值 0.612 远高于任何合理诊断阈值，阳性全丢。

### 19.5 结论与诚实边界

1. **AUC 救得回、覆盖救不回**：类别权重确实把排序能力从 0.72 拉到 0.82；但 conformal 的有限样本分位在 11 个阳性样本上极不稳定，α=0.10 给出 0.612 的等价阈值，把刚救回来的排序又压掉。这不是权重没生效，是分位数估计被样本量卡住。
2. **阈值诊断不等于可用协议**：0.30 的 best-F1 阈值是在 test 上扫出来的，只能证明"存在一个能救 recall 的阈值"，不能写成"我们找到了 0.30 并验证它有效"。要合法使用必须在 train/calibration 上定阈值、test 上验证，本轮没做这一步。
3. **ClinTox 当前仍标记为不可用端点**：三个独立失效信号（阴性对照经验 p 不达标、集大小 <1、阳性覆盖失败）继续成立；类别权重只消除了其中"AUC 低"这一项，没消除覆盖问题。
4. **对 conformal 三步曲的意义**：13–15 轮把失败定位到模型+样本量联合层；第 16 轮进一步确认模型层的排序修复存在但不能自动转化为覆盖修复。真正解决需要按类别分别校准分位数且扩大阳性样本，超出当前数据规模。

### 19.6 产物与十六轮收口

| 文件 | 内容 |
|---|---|
| bench_clintox_repair.py | 三臂类别权重对比 + 阈值诊断扫描 + conformal 回测，selftest 红绿 |
| data/clintox_repair_metrics.json | AUC/阈值/recall/MCC + conformal q 与两类覆盖 |

**十六轮收口**：conformal 四步曲（边际→条件→分组→模型层）完整闭环。最终判断是 ClinTox 的失败跨层：模型排序层可用类别权重修到 AUC 0.82，决策层受默认阈值错配影响，覆盖层受 11 例阳性样本的分位数不稳定限制。作品集正确写法是把 ClinTox 作为"小样本极端不平衡下三类失效叠加"的诊断案例，而不是作为一个成功端点。

---

## 二十、第十七轮：合法阈值选择——把 test 偷看拿掉后结论不变（2026-12-02）

### 20.1 为什么做这一步

第十六轮承认阈值 0.30 是在 test 上扫出来的诊断值，不是合法结果。本轮把 ClinTox 的 scaffold train（1169）再切成 fit 935 / calibration 234，四类阈值规则**只在 calibration 上算**，scaffold test（292，阳性 22）一次不看；选完阈值后 test 只评估一次。**重要口径**：本节的 test 盲评指标与 conformal 回测都在 scaffold test 的 seed42 一半（146 例）上算——`conformal_with_threshold` 内部再做 50/50 切分，留出 calibration，所以 292 是名义 test 规模，146 才是实际评估分母；calibration 切分是 233 例、阳性 25 例（`arms.*.calib_metrics` 的 tp+fn=25），不是"234 例、阳性约 19"。

### 20.2 协议

- 模型固定为第十六轮 AUC 最好的 balanced 臂（RF500 + ECFP4-2048 + `class_weight='balanced'`），在 fit 935 上训练。
- 四条 train-only 规则：
  - `f1_calib` / `mcc_calib`：在 calibration 网格上最大化 F1/MCC；
  - `cost_calib`：最小化 `5×FN + FP`（临床不对称代价）；
  - `prevalence_calib`：阈值取 calibration 阳性率。
- `--selftest` 验证四条规则都落在 [0.02, 0.98] 且 F1 规则与患病率规则不同。

### 20.3 实测

test AUC = **0.8384**（balanced 模型只用在 fit 935 上训练，没有 test 信息泄漏）。

| 规则 | calib 选定阈值 | calib F1 / MCC | test pred_pos | test recall | test precision | test MCC | conformal class_1 覆盖 (α0.10 / α0.05) |
|---|---|---|---|---|---|---|---|
| f1_calib | 0.460 | 0.700 / 0.700 | 1 | 0.091 | 1.000 | 0.291 | 0.0000 / 0.6364 |
| mcc_calib | 0.460 | 0.700 / 0.700 | 1 | 0.091 | 1.000 | 0.291 | 0.0000 / 0.6364 |
| cost_calib | 0.300 | 0.692 / 0.654 | 11 | 0.364 | 0.364 | 0.312 | 0.0000 / 0.6364 |
| prevalence_calib | 0.107 | 0.362 / 0.337 | 100 | 0.909 | 0.100 | 0.138 | 0.0000 / 0.6364 |

四条规则在 α=0.10 的 conformal class_1 覆盖全部为 0.0000，边际覆盖都是 0.8973、class_0 覆盖 0.970——与决策阈值无关。α=0.05 时同样四条的 class_1 覆盖升到 0.6364、边际 0.9726，仍未达 0.85 子群门。原因在本轮更清楚：conformal 的预测集阈值由 calibration 的 `1−p_true` 分位数决定，与决策阈值是两条独立的轴；调决策阈值能改 recall/precision，改不了 conformal 集合对罕见类的覆盖。

### 20.4 与第十六轮对照

- 第十六轮 test 上扫出的 best-F1 阈值是 0.30，calibration 上合法选出的 `cost_calib` 恰好也是 0.300——**这次不是偷看，是独立协议重现了同一个数**。
- 但合法性换来的结论更硬：test recall 0.364、precision 0.364、MCC 0.312 都是盲评；第十六轮的 0.682 recall（thr 0.20）没有合法来源，本轮不再引用。
- 临床不对称规则（FN=5×FP）给出与纯统计 F1/MCC 完全不同的阈值（0.300 vs 0.460）和更高的 test MCC（0.312 vs 0.291）——说明"用哪个规则"本身就是建模决定，不能事后挑。

### 20.5 诚实边界与结论

1. **阈值偷看拿掉后，ClinTox 仍然不可用**：四条合法规则里最好的 MCC 0.312、recall 0.364，都不构成可靠阳性识别；prevalence 规则 recall 0.909 但 precision 0.100，等于几乎全报阳性，临床价值有限。
2. **conformal 覆盖与决策阈值解耦**：这是本轮最有方法学价值的发现——两条轴独立，不能靠调一个救另一个。
3. **calibration 只有 234 例、阳性约 19 例**：阈值本身也有抽样误差；本轮报的是单一 seed42 切分结果，未做多 seed，不写成稳定区间。
4. **ClinTox 结论定稿**：AUC 可以合法做到 0.8384，但阳性决策与 conformal 覆盖两条路都未达标；作为"小样本极端不平衡下多轴失效"诊断案例收尾，不再继续在这条端点上投入。

### 20.6 产物与十七轮收口

| 文件 | 内容 |
|---|---|
| bench_clintox_legal_threshold.py | 四条 train-only 阈值规则 + test 盲评 + conformal 回测，selftest 通过 |
| data/clintox_legal_threshold_metrics.json | 各规则 calib 阈值 / calib 指标 / test 盲评指标 / conformal 两类覆盖 |

**十七轮收口**：第十六轮暴露了阈值偷看问题，第十七轮用严格 train/calib/test 三段切分把偷看拿掉，得到合法但同样有限的 ClinTox 结论。conformal 四步曲（边际→条件→分组→模型层）再加本轮的阈值合法化，共同给出最终判断：ClinTox 的失败是结构性的，不是某一个超参数能补的。

---

## 二十一、第十八轮：对新增五节的零上下文复核（2026-12-02）

### 21.1 为什么要单独再做一次

第十二轮用零上下文审查员抓出四类硬伤（gap 归因、head-to-head 变量、ClinTox verdict、scaler 泄漏）。但随后第十三至十七轮新增了大批数字（conformal 边际/条件覆盖、分组修复、ClinTox 模型层与合法阈值），现有证据闸仍只覆盖旧 35 数，这些新章节从未被独立核对。本轮补上这个缺口。

### 21.2 方法

先把证据闸从 35 条数字扩到 **64 条**（新增 29 条覆盖第十六至二十节），叙事规则从 6 条扩到 **11 条**（新增边际覆盖、条件塌陷、分组修复边界、ClinTox 不可用、合法阈值盲评五条）；`get_path` 支持 `arms[alpha_0.1]` 方括号键路径；selftest 覆盖 bracket 路径与全部红绿。`--selftest` PASS，全量 64/64 + 11/11 PASS。

再派零上下文子代理：只读报告第十六至二十节 + 五个原始 JSON，不读 notes/ 与历史结论，产出 `data/claim_audit_round18.json`，130 条 claim 四档判定。

### 21.3 复核结果

| 档 | 数量 | 说明 |
|---|---|---|
| exact | 28 | 逐字一致 |
| rounding | 69 | 舍入一致 |
| mismatch | 4 | 数字/口径错 |
| missing | 29 | 超出本轮 JSON 支撑范围（非错误） |

四条 mismatch 全部复算后修正：

1. **第二十节 test 分母**：报告写 scaffold test 292，实测盲评与 conformal 回测都在 seed42 的 146 例子集上（`test_diagnostic.n_test=146`）；calibration 是 233 例、阳性 25 例，不是"234 例、约 19 阳性"。已在 20.1 明确口径。
2. **第二十节 conformal class_1 覆盖**：报告写"四条规则全部 0.0000"只在 α=0.10 成立；α=0.05 是 0.6364、边际 0.9726。已把表格列改为"α0.10 / α0.05"双值，正文同步限定。
3. **第十六节集大小范围**：原写"1.05–1.19"只覆盖 THR，未含 APS 上界 1.3179；已改为"THR 1.05–1.19 / APS 1.04–1.32"，并把下界补成 0.95（ClinTox α=0.10 THR 集大小 0.9521）。
4. **第十八节两处**：oracle 覆盖报告写 0.7272（截断，JSON 实值 0.7272727…，按精度应 0.7273）；BBBP class_0 "微升到 0.457"方向错（实测 0.486→0.457 是降）。均已按 JSON 纠正。

### 21.4 结论

四条 mismatch 没有一条改变任何轮次的核心结论（边际达标、条件塌陷、ClinTox 不可用都成立），但每一条都是读者能直接指出的口径瑕疵。本轮把它们与第十二轮的四类硬伤一起收进同一条纪律：**字符串一致不等于结论对，汇总陈述必须能从 JSON 复算，方向词必须先核对方向**。

### 21.5 产物

| 文件 | 内容 |
|---|---|
| bench_evidence_audit.py | 64 数字 + 11 叙事规则，bracket 路径，selftest 红绿 |
| data/evidence_audit/evidence_audit_metrics.json | 64/64 + 11/11，total_fail=0 |
| data/claim_audit_round18.json | 零上下文 130 条四档判定，4 条 mismatch 带行号与字段路径 |

---

## 二十二、第十九轮：错误分解与集成——互补不等于增益（2026-12-02）

### 22.1 为什么做这一步

第七、八轮做过 Rad-DINO / dinov2 / ResNet18 的同协议 head-to-head，只报了配对 AUC 与 McNemar。一个自然但从未验证的问题是：三个模型的**错误是否互补**，简单集成能否超过最强的单模型。本轮回答这个问题。

资源约束：GPU 被外部进程占 3532MiB（余 2252MiB，77°C，util 95%），按机器资源红线避开 GPU 重活。本轮纯 CPU/numpy，复用第七、八轮已落盘的三个 test 概率数组（PneumoniaMNIST test，624 例正类概率），不重训练、不提特征。

### 22.2 协议

- 三个 backbone：Rad-DINO（ViT-B/14 胸片预训练）、dinov2-base（ViT-B/14 自然图）、ResNet18（ImageNet），均为冻结特征 + 线性探针，test 概率已落盘。
- 错误分解：每个样本数出三个模型判对几个，分 0/1/2/3 正确四档；oracle 上界 = 至少一个判对的比例。
- 集成：多数投票（三个二值判据 ≥2 为正）、概率均值（三概率取平均后 0.5 阈值）。
- 判定：单模型与集成的 acc/AUC 各给 2000×bootstrap CI；集成 vs 最强单模型用精确二项 McNemar；selftest 验证"三相同模型无互补"和"互补模型 oracle=1.0"。

### 22.3 实测

错误分解（n=624）：3 正确 482、2 正确 71、1 正确 35、0 正确 36。oracle 上界（≥1 正确）= **0.9423**——存在明确的互补空间，但 36 例（5.8%）三个模型全错。

| 模型 | acc [95% CI] | AUC [95% CI] |
|---|---|---|
| Rad-DINO | 0.8910 [0.8654, 0.9151] | 0.9735 [0.9633, 0.9827] |
| dinov2 | 0.8686 [0.8413, 0.8958] | 0.9511 [0.9346, 0.9661] |
| ResNet18 | 0.8413 [0.8141, 0.8702] | 0.9242 [0.9001, 0.9457] |
| 多数投票集成 | 0.8862 [0.8622, 0.9119] | — |
| 概率均值集成 | — | 0.9709 [0.9590, 0.9812] |

集成 vs 最强单模型（Rad-DINO）：多数投票 acc 0.8862 vs 0.8910，delta = **−0.0048**；McNemar 不一致对 b01=18（最强对、集成错）/ b10=19（最强错、集成对），p=1.0——无统计差异。概率均值 AUC 0.9709 也略低于 Rad-DINO 单臂 0.9735。

### 22.4 结论与诚实边界

1. **错误互补但集成无增益**：71 例恰好两个模型对、35 例恰好一个对，说明错误确实不重合；但最强单模型 Rad-DINO 已足够好，多数投票把"两对一错"里的正确票稀释掉了（b01=18）。这与第七、八轮"Rad-DINO 显著强于 ResNet18"一致——强者恒强时简单投票没有优势。
2. **oracle 0.9423 是上界不是可达值**：它要求知道哪次预测对，实际投票机制拿不到；不能写成"集成潜力 0.94"。
3. **Acc 判据与 AUC 判据不同源**：多数投票报 acc、概率均值报 AUC，二者不是同一个集成模型，表格里分列不合并。
4. **单一切分、单一 seed**：三模型概率来自同一次 test split，未做多 seed 或跨数据集验证；结论限定在这 624 例。

### 22.5 产物

| 文件 | 内容 |
|---|---|
| bench_ensemble_error.py | 错误分解 + 多数投票/概率均值 + bootstrap CI + McNemar，selftest 红绿 |
| data/ensemble_metrics.json | 四档错误分布、oracle 上界、三个单模型 + 两个集成的指标与 CI |

**十九轮收口**：前十八轮把数字、口径、泛化、阴性对照、校准、conformal 与证据链逐层做实；第十九轮补上"错误是否互补"这一问，得到明确负面结果——互补存在但集成未超最强单模型。负面结果与正面结果同等重要：它划定了"简单集成无效"的边界，避免在作品集里写出无依据的"集成提升"。

---

## 二十三、第二十轮：回归 Conformal——pIC50 预测区间首次落地（2026-12-02）

### 23.1 为什么做这一步

第十三至十九轮的 conformal 全部是**分类**预测集。制药线里还有一个从未碰过的任务类型：连续值回归。BACE 数据集自带 pIC50 列（1513 行，范围 2.54–10.52），可以直接做回归 conformal——输出的是区间 `[pred−q, pred+q]` 而非类别集合。这是作品集里第一个回归 UQ 结果。

### 23.2 协议

- 特征：ECFP4-2048 + 8 个 RDKit 描述符；`StandardScaler` 仅在描述符块上、**只用 train 拟合**（第五轮泄漏教训）。
- 切分：DeepChem 式 scaffold split（零重叠），unique 1513 → train 1211 / test 302；test 再 50/50 切 calib 151 / eval 151（seed42）。模型只在 train 1211 上 fit。
- 两模型：Ridge(alpha=10) 与 RandomForestRegressor(500 trees)。
- 区间：`q = (1−α)` 分位的 calibration 绝对残差，有限样本校正 `ceil((n+1)(1−α))/n`；判定门 `覆盖率 ≥ 1−α−0.03`。
- 红队：打乱 eval 标签后覆盖率必须塌（≥0.15 降幅）。
- selftest：合成线性数据验证覆盖达标 + 置换塌陷；PASS。

### 23.3 实测

| 模型 | α | 边际覆盖率 | 区间宽度 | MAE | RMSE | R² | 判定 | 置换后覆盖 |
|---|---|---|---|---|---|---|---|---|
| Ridge | 0.10 | 0.8874 | 2.726 | 0.664 | 0.858 | 0.614 | PASS | 0.490 |
| Ridge | 0.05 | 0.9735 | 3.600 | 0.664 | 0.858 | 0.614 | PASS | 0.649 |
| RF | 0.10 | 0.8675 | 2.703 | 0.663 | 0.858 | 0.614 | FAIL（差 0.0025） | 0.517 |
| RF | 0.05 | 0.9536 | 3.473 | 0.663 | 0.858 | 0.614 | PASS | 0.656 |

条件覆盖（按真实 pIC50 三分位）：Ridge α=0.10 三档 0.900 / 0.939 / 0.827；RF α=0.10 三档 **0.760 / 1.000 / 0.846**——低 pIC50 档与高档都欠覆盖（名义 0.90），中间档过覆盖，边际 0.8675 掩盖了子群失衡。这与第十四轮分类条件覆盖塌陷是同一现象在回归空间的复现。

Ridge 与 RF 的点预测指标几乎一致（MAE 0.6643 vs 0.6629，独立复算确认不同但极接近），但区间覆盖率在 α=0.10 差了一个判定（0.8874 vs 0.8675）——差别来自残差分布尾部，不是点预测能力。

### 23.4 诚实边界

1. 等宽区间 `[pred−q, pred+q]` 是 split conformal 的最简形式，不随输入异方差调整；条件覆盖塌陷正是这个简化的代价。若要修需做 normalized conformal（用局部尺度估计缩放残差），本轮未做。
2. RF α=0.10 的 0.8675 距门 0.8700 仅差 0.0025，属边界判定；不把它包装成"接近达标"，原始 verdict 是 FAIL。
3. 区间宽度 2.7–3.6 个 pIC50 单位相对于数据标准差约 1.4 偏宽；覆盖率达标有 sharpness 代价。
4. 红队置换覆盖 0.49–0.66 远低于真实覆盖，证明判定门能红——但置换只打乱 eval 标签、未打乱 calib，是受控的可交换性破坏。

### 23.5 产物与二十轮收口

| 文件 | 内容 |
|---|---|
| bench_conformal_regression.py | 回归 split conformal + 两模型 + 条件覆盖 + 置换红队，selftest 通过 |
| data/conformal_regression_metrics.json | 2 模型 × 2 α 的覆盖率/宽度/MAE/RMSE/R²/分档覆盖/红队 |

**二十轮收口**：第十三至十九轮把分类 conformal 从边际推到条件、分组、模型与集成；第二十轮首次把 conformal 扩展到回归，得到"边际大多达标、条件覆盖仍塌、等宽区间是代价"的同构结论。作品集现在同时有分类预测集与回归预测区间两种 UQ 产物。

---

## 二十四、第二十一轮：Normalized Conformal——修复尝试失败（2026-12-02）

### 24.1 为什么做这一步

第二十轮把"等宽区间导致条件覆盖塌陷"列为明确留白，并点名 normalized conformal 是标准修法。本轮实现它并做同协议对照，检验能否真的救回 RF α=0.10 的分档覆盖（0.760 / 1.000 / 0.846）。

### 24.2 协议

- 尺度估计（只用 train，不碰 eval 标签）：8 维描述符（train 统计量标准化）里对 train 分子做 kNN（k=25），`s(x) = 中位数(|train 残差| of 25 邻居) + 1e−3`。
- Normalized split conformal：`score_i = |y_i−pred_i| / s(x_i)` 在 calib 上取 (1−α) 有限样本分位 q；区间 `[pred(x) − q·s(x), pred(x) + q·s(x)]`——区间宽度随局部难度变化。
- 与第二十轮**同一** scaffold split、同一 seed42 calib/eval 两半、同一 Ridge/RF 模型。
- 判定：边际 ≥ 1−α−0.03；每个 pIC50 三分位档 ≥ 0.85；置换 eval 标签红队塌陷。
- selftest：合成异方差数据（噪声随 |x₀| 增大）验证 normalized 抬高最差分档覆盖；PASS。

踩坑：首版 `evaluate(yev, p_ev, None, alpha)` 会用 eval 残差自己算 q（自我校准），使 constant baseline 的 by_band 偏乐观；加 `q_override` 强制用 calib 推出的 q 评估后，constant 数字与第二十轮复现一致（RF α=0.10 bands 0.760/1.000/0.846）。

### 24.3 实测

| 模型 | α | 等宽边际 / 最差分档 | Normalized 边际 / 最差分档 | 宽度 等宽→norm | 判定 |
|---|---|---|---|---|---|
| Ridge | 0.10 | 0.8874 / 0.827 | 0.8675 / 0.840 | 2.726→2.724 | 等宽边际 PASS（条件 FAIL）；normalized 边际 FAIL |
| Ridge | 0.05 | 0.9735 / 0.962 | 0.9536 / 0.923 | 3.600→3.527 | 两法都 PASS |
| RF | 0.10 | 0.8675 / 0.760 | 0.8477 / 0.800 | 2.703→2.732 | 两法都 FAIL |
| RF | 0.05 | 0.9536 / 0.923 | 0.9669 / 0.920 | 3.473→3.932 | 两法都 PASS |

分档细节：RF α=0.10 等宽 0.760/1.000/0.846 → normalized 0.800/0.939/0.808——最低档从 0.760 抬到 0.800，但最高档从 0.846 掉到 0.808，边际从 0.8675 掉到 0.8477。Ridge α=0.10 三档从 0.900/0.939/0.827 变成 0.840/0.878/0.885——趋于均匀但整体下移。

### 24.4 结论：修复尝试失败

1. **Normalized conformal 在真实 BACE 上没有修复条件覆盖，反而拉低边际覆盖**。selftest 的合成异方差数据上它有效，真实数据上 kNN 描述符空间的残差尺度估计没抓住 pIC50 误差的异方差结构——描述符相似不等于预测误差相似。
2. 分档确实变均匀了（Ridge 0.900/0.939/0.827 → 0.840/0.878/0.885，极差从 0.112 收窄到 0.045），但 uniformity 不是 coverage——低档 0.900→0.840、中档 0.939→0.878 下移，高档 0.827→0.885 上升但不足以补偿，整体边际下移导致 FAIL。
3. α=0.05 两法都达标，说明问题是 α=0.10 下区间太窄时尺度估计的噪声被放大，不是方法本身完全无效。
4. 红队置换覆盖 0.52–0.67，仍远低于真实覆盖，判定门能红。

### 24.5 诚实边界

- k=25 是单一超参，未扫 k∈{10,25,50,100}；本轮结论是"k=25 的 kNN 尺度估计无效"，不推广为"所有 normalized conformal 都无效"。
- 尺度只用 8 个描述符，未用 ECFP4 指纹或模型自身的不确定性（如 RF 树间方差）；后两者是未试的替代尺度。
- 单一 seed42 切分、单一 scaffold split，未做多切分稳定性。
- 负面结果照实写：本轮是一次失败的修复尝试，不包装成"改善了均匀性所以部分成功"。

### 24.6 产物与二十一轮收口

| 文件 | 内容 |
|---|---|
| bench_conformal_normalized.py | kNN 尺度 normalized conformal + 等宽基线对照 + 置换红队，selftest 通过 |
| data/conformal_normalized_metrics.json | 2 模型 × 2 α 的等宽/normalized 边际与分档覆盖、宽度、红队 |

**二十一轮收口**：第二十轮留下"等宽→normalized"的修复问题，第二十一轮用同协议对照给出明确答案——在这份数据、这个尺度估计下修不动，且拉低边际。作品集现在有一对完整的"问题 + 失败修复尝试"记录，这比只报成功更有审稿价值。

---

## 二十五、第二十二轮：替代尺度扫描——找到 winner 但它是选择效应（2026-12-02）

### 25.1 为什么做这一步

第二十一轮的诚实边界留了两条未试通道：RF 树间方差作尺度、扫 k。本轮把两者都试了，并**额外做了一个选择效应检验**——因为扫 k 选最优本身就是在同一 eval 上挑，与第二轮 ClinTox 阈值偷看是同类问题。

### 25.2 协议

- 尺度集合：constant / kNN descriptor k∈{10,25,50,100} / RF 树间预测标准差（仅 RF 臂）。
- 同一 scaffold split、同一 seed42 calib/eval、同一 Ridge/RF。
- 判定：边际 ≥ 1−α−0.03 且三个 pIC50 三分位档均 ≥ 0.85 且置换红队塌陷。
- 选择效应检验：把扫出来的 winner（Ridge + k=50 + α=0.10）在**另外 5 个 calib/eval seed**（0,1,2,3,4）上重跑，看是否稳定。

### 25.3 实测

| 模型 | α | 尺度 | 边际覆盖 | 最差分档 | 平均宽度 | 判定 |
|---|---|---|---|---|---|---|
| Ridge | 0.10 | constant | 0.8874 | 0.827 | 2.726 | FAIL |
| Ridge | 0.10 | kNN k=10 | 0.8940 | 0.860 | 3.362 | PASS |
| Ridge | 0.10 | kNN k=50 | 0.9007 | 0.885 | 2.819 | PASS |
| Ridge | 0.10 | kNN k=25 / k=100 | 0.8675 / 0.8609 | 0.840 / 0.820 | — | FAIL |
| RF | 0.10 | constant / k∈{10,25,50,100} / tree_std | 0.8411–0.8675 | 0.720–0.800 | 2.3–2.8 | **全 FAIL** |
| Ridge/RF | 0.05 | 除 RF+k=100 外 | 0.934–0.980 | ≥0.840 | 3.0–4.7 | 大多 PASS |

RF 的树间方差作尺度在 α=0.10 是 0.8411 / 最差分档 0.740——未优于 kNN：边际与 k10/k50 持平（同为 0.8411）、低于 k25 的 0.8477 与 k100 的 0.8543，最差分档 0.740 略好于 k50 的 0.72；区间宽度 2.321 最窄但覆盖不够。α=0.05 所有尺度（除 RF+k100）都达标，说明 α=0.10 下区间过窄是根本约束。

### 25.4 选择效应检验：winner 不稳

把 Ridge + k=50 + α=0.10 在 6 个 seed 上重跑：

| seed | 边际覆盖 | 最差分档 | 判定 |
|---|---|---|---|
| 0 | 0.9338 | 0.900 | PASS |
| 1 | 0.9338 | 0.8824 | PASS |
| 2 | 0.8477 | 0.7843 | FAIL |
| 3 | 0.8278 | 0.760 | FAIL |
| 4 | 0.8609 | 0.840 | FAIL |
| 42 | 0.9007 | 0.8846 | PASS |

**6 个 seed 只有 3 个 PASS**。k=50 在 seed42 上的 PASS 是选择效应——在同一 eval 上扫 k 选最优，再在同一 eval 上报结果，等于自己给自己判卷。这与第十六轮 ClinTox"test 上扫阈值"、第十七轮用 train/calib 修正是同一类错误的不同实例。

### 25.5 结论与诚实边界

1. **替换尺度在 Ridge α=0.10 上确实存在可达配置**（k=10 / k=50 在 seed42 过门），但换 seed 后不稳（3/6），不能写成"normalized conformal 有效"。
2. **RF 臂所有尺度在 α=0.10 全 FAIL**——第二十一轮"RF 修不动"的结论在本轮扩张尺度集后依然成立，且树间方差也未救回。
3. α=0.05 两模型大多达标，再次说明问题是窄区间的覆盖-锐度权衡，不是尺度估计本身。
4. 正确的下一步不是"采用 k=50"，而是**在 train 内部嵌套选 k**（train 内 OOF 定 k，再看 test），本轮未做，留白。

### 25.6 产物与二十一轮收口

| 文件 | 内容 |
|---|---|
| bench_conformal_scales.py | 6 尺度 × 2 模型 × 2 α 对照 + 置换红队，selftest 通过 |
| data/conformal_scales_metrics.json | 全部尺度组合的覆盖/宽度/分档/红队 |
| data/conformal_scales_seed_stability.json | winner 的 6-seed 稳定性（3/6 PASS） |

**二十二轮收口**：第二十一轮一次失败修复 → 第二十二轮扩大尺度集找到表面 winner → 选择效应检验证明 winner 不稳。三轮连起来给出的纪律比任何单点结论都重要：**在评估集上扫超参选出的配置，不能在同一评估集上报喜讯**；这与 ClinTox 阈值、零上下文复核共同构成作品集的方法学主线。

---

## 二十六、第二十三轮：第19-22轮零上下文复核（2026-12-02）

### 26.1 为什么要做

第十八轮对第13-17轮做过零上下文复核并抓出四条口径错，但第19-22轮新增的集成、回归 conformal、normalized 修复与尺度扫描四节从未被独立核对。证据闸也只覆盖到第17轮的 64 数字。本轮补齐。

### 26.2 方法

扩展 bench_evidence_audit.py：CLAIMS 64→84（新增 20 条覆盖集成/回归/normalized/尺度扫描），NARRATIVE_RULES 11→15（新增集成无增益、回归 conformal、normalized 失败、选择效应四条），selftest 红绿 15 规则 PASS。`alpha_0.1` 这类含点键必须用方括号路径 `arms.ridge[alpha_0.1]`，否则 get_path 按点拆成 alpha_0 报 KeyError——已修。`data/conformal_scales_seed_stability.json` 补 `n_pass/n_seeds/n_fail=3/6/3` 汇总字段供机器复算。全量 84/84 + 15/15 PASS。

再派零上下文子代理，只读第二十二至二十五节 + 五个新 JSON，判 116 条：exact 55 / rounding 33 / mismatch 3 / missing 25。

### 26.3 三条 mismatch（全是方向词/汇总陈述，数字本身都对）

1. 第二十三节写"高 pIC50 档过覆盖"——实测 RF α0.10 高档 0.846 仍欠覆盖（名义 0.90），过覆盖的是中间档 1.000。已改。
2. 第二十四节表格写 Ridge α0.10"两法都边际 FAIL"——实测等宽 0.8874 ≥ 0.87 是 PASS（但条件 FAIL），只有 normalized 0.8675 边际 FAIL。已改为分别标注。
3. 第二十四节写"三档一起下移"——实测 Ridge normalized 后低档 0.900→0.840、中档 0.939→0.878 下移，高档 0.827→0.885 上升但不足以补偿。已改。

四个重点均一致：winner seed42 PASS 且 6 seed 3 PASS/3 FAIL；集成 delta_acc −0.0048 方向对；RF α0.10 coverage 0.8675 FAIL 如实写；normalized 失败结论有边际 0.8675→0.8477 支撑。

### 26.4 结论

三条错都没有改变任何核心结论（集成无增益、回归边际多数达标、normalized 修复失败、选择效应存在），但都是读者能直接指出的方向错误。这是第十二轮以来第二次"机器 84/84 PASS 但人读抓出方向词错"——再次证明字符串一致不等于结论对。本轮后证据闸覆盖 84 数字 + 15 叙事规则，报告对第13-23轮全部数字有机器绑定。

### 26.5 产物

| 文件 | 内容 |
|---|---|
| bench_evidence_audit.py | 84 数字 + 15 叙事规则，方括号键路径，selftest 红绿 |
| data/evidence_audit/evidence_audit_metrics.json | 84/84 + 15/15，total_fail=0 |
| data/claim_audit_round23.json | 零上下文 116 条四档判定，3 条 mismatch 带行号与字段路径 |

**二十三轮收口**：第13-23轮共 11 轮把 conformal 从分类推到回归、从边际推到条件、从修复推到选择效应，并用三轮零上下文复核（12/18/23）把口径漂移逐轮清掉。下一轮应转其他方向或全报告封版。

---

## 二十七、第二十四轮：ECE bin 敏感性——校准排序稳不稳（2026-12-02）

### 25.1 为什么做这一步

第四、十三轮的 ECE 都用固定 15 bins，并据此说"BBBP 校准好、EEG 差""Rad-DINO ECE 0.1015"。从未验证过：换一个 bin 数，排序会不会翻转？若翻转，所有基于单一 bin 数的"谁校准更好"都不可靠。

### 25.2 协议

- 数据：PneumoniaMNIST test（624 例，正类 390），三个已落盘 test 概率数组（Rad-DINO / ResNet18 / dinov2），不重训。
- 六种 ECE 方案：等宽 5/10/15/20/50 bins + 等频 10 bins。
- 判据：三模型的 ECE 排序（小→大）在六种方案下必须一致；bootstrap 2000×给 ECE 差值 CI。
- 红队 selftest：构造两模型 ECE 差在 5 bins 与 50 bins 异号的可翻转案例，检测闸能识别排序不稳；绿案验证稳定排序；均 PASS。

### 25.3 实测

| 方案 | Rad-DINO | dinov2 | ResNet18 | 排序（小→大） |
|---|---|---|---|---|
| 等宽 5 | 0.0995 | 0.1116 | 0.1458 | raddino > dinov2 > resnet18 |
| 等宽 10 | 0.1007 | 0.1177 | 0.1481 | raddino > dinov2 > resnet18 |
| 等宽 15 | 0.1015 | 0.1183 | 0.1474 | raddino > dinov2 > resnet18 |
| 等宽 20 | 0.1034 | 0.1203 | 0.1481 | raddino > dinov2 > resnet18 |
| 等宽 50 | 0.1102 | 0.1282 | 0.1548 | raddino > dinov2 > resnet18 |
| 等频 10 | 0.1017 | 0.1186 | 0.1459 | raddino > dinov2 > resnet18 |

六种方案排序完全一致（1 个 distinct ranking）。ECE 绝对值随 bin 数上升（0.1015→0.1102），这是 bin 增多捕捉更细粒度失配的正常现象，不改变排序。

bootstrap CI（等宽 15）：Rad−ResNet = −0.0459 [−0.0693, −0.0198] 排除 0；dinov2−ResNet = −0.0291 [−0.0511, −0.0065] 排除 0；Rad−dinov2 = −0.0167 [−0.0370, +0.0073] **跨 0**——Rad-DINO 与 dinov2 的校准差距统计上不显著。

### 25.4 结论与诚实边界

1. **校准排序稳健**：Rad-DINO 校准最好、ResNet18 最差，六种 bin 方案一致，这对作品集里"Rad-DINO 既 AUC 高又校准好"的陈述是正面证据。
2. **但相邻两强差距不显著**：Rad-DINO 与 dinov2 的 ECE 差 CI 跨 0，不能写"Rad-DINO 校准显著优于 dinov2"，只能写排序一致的点估计。
3. **只验证了一个数据集**：PneumoniaMNIST 二分类；第七、八轮的 head-to-head 与消融也在这一个 test 上，本轮不扩展到 DermaMNIST（7 类，需重训取概率，GPU 被外部占）。
4. **ECE bin 敏感性不是校准充分性的证明**：排序稳说明比较可靠，不说明 0.1015 本身"好"——绝对 ECE 仍高于理想值，只是相对最好。

### 25.5 产物与二十四轮收口

| 文件 | 内容 |
|---|---|
| bench_ece_bins.py | 6 方案 ECE + bootstrap CI + 排序翻转红队，selftest 通过 |
| data/ece_bin_sensitivity.json | 三模型 × 6 方案的 ECE、排序、差值 CI |

**二十四轮收口**：在资源受限（GPU 外部占用）下用纯 CPU 复用已落盘概率，验证了前几轮校准结论的 bin 稳健性——排序稳、相邻差不显著。这是"给已有结论补稳健性证据"型增量，不新增模型、不重训练。

---

## 二十八、第二十五轮：跨方向 ECE bin 敏感性——第四轮结论的稳健性检验（2026-12-02）

### 27.1 为什么做这一步

第四轮报告 BBBP ECE=0.0409（校准好）、EEG ECE=0.1521（差）——但那是 15 bins 单点，且 EEG 只用了 CSP 协议。第二十四轮证明影像三模型的校准排序跨 6 种 bin 方案稳定；本轮把同一检验推广到第四轮的两个方向，并额外拆出 EEG 的黎曼臂。

### 27.2 协议与踩坑

- BBBP：full-fit 5-fold OOF（照第四轮口径，非 scaffold split），n=2039；ECFP4-2048 + RF300。
- EEG：复用第五轮已落盘的 9 被试 subject-specific OOF 概率（405 条），CSP+LR 与黎曼 TangentSpace+LR 两臂。
- 六种 bin 方案：等宽 5/10/15/20/50 + 等频 10；selftest 造反转概率红队能翻排序。

三处真 bug 修正：①脚本初版重下载 27 个 EDF 并跑 MNE 拼接+tangent space，13 分钟无输出；改为复用已落盘 JSON 概率；②EEG 的 y 编码是 {1,2} 而概率是 0-1，直接算 ECE 得 0.99（错值，此过程修正为运行日志事实、非可复算指标），映射成 {0,1} 后正常；③stdout 打印硬编码旧键 `eeg`，产物本身正确。

### 27.3 实测

| 方案 | BBBP | EEG 黎曼 | EEG CSP | 排序 |
|---|---|---|---|---|
| 等宽 5 | 0.0365 | 0.0763 | 0.1488 | BBBP > 黎曼 > CSP |
| 等宽 10 | 0.0409 | 0.0893 | 0.1641 | 同上 |
| 等宽 15 | 0.0409 | 0.0971 | 0.1555 | 同上 |
| 等宽 20 | 0.0471 | 0.0955 | 0.1700 | 同上 |
| 等宽 50 | 0.0561 | 0.1187 | 0.2018 | 同上 |
| 等频 10 | 0.0401 | 0.0880 | 0.1582 | 同上 |

三种排序在全部 6 种方案下完全一致（`ranking_stable=True`），第四轮"BBBP 好、EEG 差"结论跨 bin 稳健。

### 27.4 新信息与诚实边界

1. **第四轮的 EEG ECE=0.1521 是协议依赖**：那是 CSP+LR、15 bins 的值；同一数据换黎曼 TangentSpace+LR 只要 0.0971（ew15）。"EEG 校准差"不能写成数据属性，必须带协议。这与第五轮黎曼在 pooled LOSO 上比 CSP 好的方向一致，但两处都受后续预注册反转的约束（预注册冻结成单次 fit 后黎曼优势消失），所以此处只报校准差异，不外推到准确率。
2. **BBBP 口径**：full-fit OOF 与严谨分子线的 scaffold split 不同，此处 ECE 0.0409 不意味着 scaffold 协议下也校准好。
3. **EEG 样本量**：405 条 subject-specific OOF，不是跨被试；BBBP 与 EEG CSP 的 ECE 总体随 bin 数上升；EEG 黎曼臂 ew15→ew20 略降（0.0971→0.0955），ew50 才升到 0.1187。
4. **单一数据集对**：BBBP 二分类 + EEG 运动想象二分类，不推广到影像多分类或多端点。

### 27.5 产物与二十五轮收口

| 文件 | 内容 |
|---|---|
| bench_ece_crossdomain.py | BBBP OOF 重算 + EEG 概率复用 + 6 bin 方案，selftest 红绿 |
| data/ece_crossdomain.json | 3 臂 × 6 方案 ECE 与排序稳定性 |
| data/ece_crossdomain_probs.npz | 3 臂 OOF 概率与标签，供后续重分析 |

**二十五轮收口**：第二十四轮证明影像排序跨 bin 稳，本轮证明跨方向（分子/脑机）结论也跨 bin 稳，但拆出了第四轮没看到的协议依赖——EEG 校准差是 CSP 协议的性质，黎曼协议下明显改善。


---

## 二十九、第二十六轮：第 19–25 轮零上下文复核 + 证据闸扩到 92/17（2026-12-02）

### 28.1 方法

封版前把证据闸从 84 数字 / 15 叙事扩到 **92 数字 / 17 叙事**：新增 8 条 claim（ECE bin 敏感性 3 条、跨方向 ECE 3 条、集成 2 条）+ 2 条叙事规则（bin 排序稳、EEG 协议依赖）。删掉一条 bool-only claim（`ranking_stable_across_all_schemes` 无法字面绑定，由叙事规则覆盖）。`--selftest` PASS，全量 92/92 + 17/17。

派零上下文子代理只读第二十二至二十七节 + 7 个原始 JSON，产出 `data/claim_audit_round26.json`：159 条四档判定（exact 54 / rounding 64 / mismatch 3 / missing 38），每条带行号与字段路径。

### 28.2 三条 mismatch 全修

| 位置 | 旧写法 | JSON 真值 | 修正 |
|---|---|---|---|
| line 1164 | α=0.05 除 RF+k100 外边际 0.927–0.980 | 排除 RF+k100 后最小是 rf_tree_std 0.9338 | 范围改 0.934–0.980 |
| line 1166 | 树间方差"比 kNN 更差" | 边际 0.8411 与 k10/k50 持平、低于 k25/k100；最差分档 0.740 略好于 k50 的 0.72 | 改"未优于 kNN"并写全对照 |
| line 1315 | ECE 随 bin 数上升 | EEG 黎曼 ew15 0.0971 → ew20 0.0955 下降 | 改为 BBBP/CSP 总体上升、黎曼臂先降后升 |

另 line 1296 的"EEG y 从 {1,2} 映射到 {0,1}、旧错值 0.99"被判 missing-evidence——该方法是过程修正而非可复算指标，已标为运行日志事实。

### 28.3 结论

第 12、18、23、26 轮四次零上下文复核累计抓出 14 条 mismatch，全部为范围/方向/口径瑕疵，无一条改变核心结论。这构成一个稳定模式：**事实层（数字）经多闸后已可靠，出错的高发区是汇总句里的范围词和方向词**。封版纪律：任何含"全部/都/比…更/随…上升"的句子，必须逐条回 JSON 复算后才能写入。

### 28.4 产物

| 文件 | 内容 |
|---|---|
| bench_evidence_audit.py | 92 数字 + 17 叙事规则，红绿 selftest |
| data/evidence_audit/evidence_audit_metrics.json | 92/92 + 17/17，total_fail=0 |
| data/claim_audit_round26.json | 零上下文 159 条四档判定，3 条 mismatch 带 fix |

---

## 三十、第二十七轮：细胞通讯 BH-FDR 与置换负对照（2026-12-02）

### 29.1 为什么做这一步

第二轮报告"126 对显著通讯 (p<0.05)"，但 `adv_scrna_communication.py:58` 的 `pval = (null >= obs).mean(axis=0)` 只在每个 sender×receiver×pair 单元内比较，7×7×15=735（去掉对角 630）个检验从未做多重校正——按 p<0.05 期望约 31 对假阳性。第五轮另报的"83 对 BH-FDR"来自不同底物，两者口径混淆。本轮在同一数据上把校正和负对照一次做全。

### 29.2 协议

- 数据：PBMC3k 原始 2700 细胞 × 32738 基因 → QC 后 2643 细胞 × 13714 基因；`processed_advanced.h5ad`（2643 细胞，7 种注释类型），raw counts → CP10K → log1p，15 对 canonical LR。
- 观测：sender 配体均值 × receiver 受体均值；1000 次标签置换建 null，逐单元 p = (null ≥ obs) 比例。
- BH-FDR 跨全部 630 个非对角检验（selftest 验证单调性与均匀 null 下 ≤2 个发现）。
- 负对照：把观测标签本身置换一次，走完全相同的 1000 次置换 + BH 流程，看 null 下是否造出显著对。

### 29.3 实测

| 项 | 真实标签 | 置换标签（负对照） |
|---|---|---|
| 检验数 | 630 | 630 |
| p<0.05 | 126 | 29 |
| BH-FDR q<0.05 | **83** | **0** |
| 最小 q | 0.0000 | 0.7200 |

流水线判定 `pipeline_clean=True`：置换标签下 0 个 q<0.05 发现，最小 q=0.72，未造出假通讯。真实标签下 126→83 的收缩（−43 对，34%）正是多重校正的代价，与第五轮 83 一致——本轮把两条底物统一了。最强对仍是 B↔cycling 的 CD74-MIF（score 6.09，p=0.000），CORNERSTONE 结果经得起 FDR。

### 29.4 诚实边界

1. **LR 对列表是手工挑的 15 对已知在人 PBMC 表达的基因**，不是全基因组筛选；结论只对这 15 对成立。
2. 置换检验在每单元内用 1000 次，最小可分辨 p≈0.001；83 对里最强那批 p=0 是"低于分辨率"，不是精确零。
3. 负对照只证明这条流水线在标签可交换时不造假阳性，不证明生物学因果——B↔cycling 的 CD74-MIF 仍是相关性。
4. 此处 7 类来自 res=1.0 注释；第十八节已记录分辨率与跨组织边界（heart_1k_v3 人类 marker 符号 8/8 不匹配）。

### 29.5 产物与二十七轮收口

| 文件 | 内容 |
|---|---|
| bench_scrna_comm_rigorous.py | BH-FDR + 置换负对照，selftest 红绿 |
| data/scrna_comm_rigorous_metrics.json | 真实/置换两臂的 p05/q05/minq 与 top5 通讯 |

**二十七轮收口**：第 2 轮的 126 对与第 5 轮的 83 对在同一底物上统一——126 是未校正、83 是 BH-FDR 后；负对照证明流水线干净（置换标签下 0 个显著）。单细胞方向此前 26 轮没有独立阴性对照，本轮补齐。
