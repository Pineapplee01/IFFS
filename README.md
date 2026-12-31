# IFFS

## 当前研究主张与实验记录

**GB-LCG 能将入选字段的经验条件信息得分分解到各个粒球。** 固定全局最小控制项后，各球的样本权重乘局部条件熵下降，相加等于该字段得分。X-IIoTID 的监督版本在第 5 步有 15/15 折退化为单球，因此这些折没有额外的空间定位能力。当前不主张全面优于 CMIM、更快或更容易被人理解。

- [证明、真实案例和适用边界](gb_feature_selection/docs/local_contributions.md) · [后续可视化和可解释性实验](gb_feature_selection/docs/explanation_plan.md)
- [全量五种子三折](gb_feature_selection/verified/safe_full/README.md) · [自然约简与同预算比较](gb_feature_selection/verified/natural_full/README.md) · [Excel 对照](gb_feature_selection/verified/natural_full/comparison.xlsx)
- 在仓库根目录运行 `python gb_feature_selection/scripts/check_contributions.py`，无需训练数据即可复核 180 次评分分解和 13,558 条分组记录。

![粒球贡献累计份额](gb_feature_selection/verified/natural_full/concentration.png)

## 早期研究记录

以下历史研究子集和合成实验单独保留。当前结论及全量协议以上方链接为准。

[2026-12-14 真实数据诊断与旧基线更正](gb_feature_selection/verified/reference_diagnosis/README.md) · [预算、分裂和稀疏性实验](gb_feature_selection/verified/followup/README.md)

工业互联网入侵检测中的**粒球局部条件增益**特征选择（Granular-Ball Local Conditional Gain，GB-LCG）。

在固定字段预算下，为多分类流量检测器逐轮选出一个字段子集：用粒球承载已选字段定义的局部样本群，在球内计算候选字段的类别熵下降，并对每个已选字段做最小剩余增益校正。

---

## 状态

**2026-12-14 留出测试已完成**　[测试与后续实验报告](gb_feature_selection/verified/followup/README.md)记录 3922 条留出样本上的冻结比较。5 字段测试 Macro-F1 为旧 gain 0.8318、分位数候选 0.8628、联合离散 CMI 0.8719。以下记录按开展阶段保留，早期的“测试集未评分”仅指当时状态。新增分裂与分箱变体只做验证集探索。

**2026-12-14 复验**　[粒球分裂与候选分箱实验](gb_feature_selection/verified/granularity/README.md)记录了旧合成结果的列序复现、少数类机制对照及 X-IIoTID 19 类分组抽样验证。固定 5 字段，旧 gain、bic、gain 加分位数候选编码、直接联合离散 CMI 的验证 Macro-F1 依次为 0.8245、0.8218、0.8474、0.8613。测试集未评分。旧默认配置保留，以下早期试验与新验证集不能直接比较。

**研究进行中。当前实测不支持方法优越性。**

`gb_feature_selection/verified/` 下的快速配置结果（10 种子、64 棵树、预算 k=5）为：

| 数据 | all_features | cmim | gb_equal_m | gb_geometry | gb_purity |
|---|---:|---:|---:|---:|---:|
| synthetic | 0.8757 | 0.8669 | 0.8711 | 0.8668 | 0.8689 |

旧记录（2 种子）中 `gb_purity` 与 `gb_geometry` 并列 0.8699 / 0.6925，**原因是缺陷而非巧合**：`purity_limit=0.93` 是绝对纯度阈值，在 4 类问题上几乎不触发，监督项等于不存在。已改为"分裂纯度增益 < 1 − purity_limit 才停"（`purity_mode=gain`），叶球由 167 降到 71，入选集合开始与几何对照分离；`gb_purity − gb_geometry` 的配对差从 10 个种子中 9 个恰好为 0，变为均值 +0.0021（Wilcoxon p=0.22，n=10 的最小可检测效应为 0.0049，需约 56 个种子才有 80% 功效）。

即便如此，**这仍不构成有效性证据**：同一 fixture 上 18 字段的 all_features 比任何 5 字段方法高 0.6–0.8 个百分点，说明该 fixture 里预算只是减分项；方法要利用的三类结构（字段冗余、标签捷径、会话泄漏）在合成数据里都不存在。正式实验（X-IIoTID 全量 59 字段、会话级划分、10 种子 500 棵树、同预算对照、预注册主对比）尚未完成。机制层面唯一站得住的证据是构造性检验：在已知真值的 oracle fixture 上，本方法 10/10 找回仅通过交互项有效的字段，CMIM 为 1/10。

本项目当前的确定产出是**形式化**，不是性能：把粒球特征选择的局部量从"评价量"改为"排序量"，并给出该改动的代价（漂移项）与边界（退化条件）。详见 `materials/Formalization.md`。

---

## 1. 问题

工业流量检测器的输入是连接/会话级字段，部署侧对字段数有硬约束（可采集、可解析、可解释）。因此目标不是"找最小充分子集"（约简），而是

\[
S^{*}=\arg\max_{\substack{S\subseteq A\\ \lvert S\rvert\le B}}\ \mathrm{MacroF1}\left(f^{(S)}_{\theta^{*}(S)};\mathcal{D}_{\mathrm{va}}\right).
\]

外层是 \(\binom{d}{B}\) 规模的离散组合搜索，内层每次重训分类器。取 \(d=80,\ B=5\)，外层约 \(2.4\times10^{7}\) 个状态，不可直接求解，必须用过滤式代理。

约简与固定预算不是同一个问题：存在只有全集才能保持分辨能力的数据，也存在约简远小于预算的数据。预算必须显式写入约束。

---

## 2. 方法

对已选字段 \(S\)，用纯度引导的粒球集 \(GB(S)=\{GB_1,\dots,GB_m\}\) 承载局部样本群，\(GB_i=(X_i,c_i,r_i)\)，\(n_i=\lvert X_i\rvert\)。

**局部条件增益**

\[
G(a\mid S)=\sum_{i=1}^{m}\frac{n_i}{n}\left[H_i(Y)-H_i(Y\mid a)\right]=I\left(a;Y\mid GB(S)\right).
\]

右端等式是定理而非定义，它把"球内类别熵下降"变成以粒球为条件的互信息。

**冗余校正**

\[
R(a\mid S)=\min_{g\in S}I\left(a;Y\mid GB(S),g\right),
\qquad
R(a\mid\emptyset)=I(a;Y).
\]

取最小值意味着候选字段必须相对每一个已选字段都有剩余信息。若 \(a\) 是某个已选字段的函数，对应项为 0。

**选择**

\[
a_{t+1}=\arg\max_{a\in A\setminus S_t}R(a\mid S_t),
\qquad
S_{t+1}=S_t\cup\{a_{t+1}\},
\]

逐轮重建 \(GB(S_{t+1})\)，直到预算 \(B\) 或触发停机判据 \(H(Y\mid GB(S_t))<\tau\)、\(\max_a R(a\mid S_t)<\epsilon\)。

---

## 3. 与现有粒球特征选择的区别

五篇参考文献（SFS-GBC、GBDH-FS、GBCFS、模糊优势粒球、Ze-MGM）的局部量都只依赖 \((S,GB_i)\)，回答"这个球有多纯、多紧、多可分辨"。本项目多一个候选维度，回答"在这个球里加入 \(a\) 还能降多少熵"。

| 维度 | 现有粒球方法 | 本项目 |
|---|---|---|
| 局部量的参数 | \((S,GB_i)\) | \((S,GB_i,a)\) |
| 评价对象 | 球有多好 | 球内加入 \(a\) 还能降多少熵 |
| 差分位置 | 先聚合，跨两套粒化做差 | 同一套粒化内先差分再聚合 |
| 冗余粒度 | 子集级 / 全局 | 球内级 / 局部条件化 |
| 局部量的角色 | 评价量 | 排序量 |
| 预算 | 约简 / 自动定长 | 显式硬预算 \(B\) |

**差分位置**是最实质的一处。既有方法用 \(\Delta(a\mid S)=H(Y\mid GB(S))-H(Y\mid GB(S\cup\{a\}))\) 排序候选，两次熵对应两套粒化，差值等于"信息增量"加"粒化漂移"：

\[
\delta(a\mid S)=H\left(Y\mid GB(S),a\right)-H\left(Y\mid GB(S\cup\{a\})\right).
\]

本项目把 \(G\) 固定在 \(GB(S)\) 上，只换条件变量，使差值可单独归因于候选字段。

\(\delta\) 不可能被消除：\(\delta\equiv0\) 的充分条件递归展开后等价于"按已选字段取值元组分组"，此时 \(G=I(a;Y\mid S)\)，粒球不再有贡献。所以 \(\delta\ne0\) 是粒球存在的代价——用粗化换熵的可估性。工程目标是控制而非消除它（调节 `min_samples` 与纯度阈值，并在诊断中同时计算 \(G\) 与 \(\Delta\)）。

---

## 4. 仓库结构

```text
.
├── README.md
├── materials/                    文档
│   ├── Formalization.md          形式化：数据、目标、框架、定理与命题、方法、对比、工程约束
│   ├── Motivation.md             研究动机：通用框架、已有方法不足、本项目改进、研究问题
│   ├── Background.md             项目背景：工业 IIoT、流量侧检测、文献方法、与课题 PDF 的对应
│   ├── Analysis.md               九篇参考文献的数据集、实验与指标分析
│   └── X-IIoTID.md               X-IIoTID 数据集实测：字段、标签体系、分布、质量问题
├── gb_feature_selection/         实现（Python 包 trustlab-gbfs）
│   ├── gbfs/                     粒球、互信息、选择器、实验编排、报告
│   ├── configs/                  demo.json / study.json
│   ├── tests/                    单元测试
│   ├── scripts/                  冒烟与报表脚本
│   ├── docs/DATA.md              数据接入说明
│   └── verified/                 已验证运行产物与测试日志
├── datasets/                     数据集目录骨架（仅 .gitkeep 入库，数据文件忽略）
├── references/                   参考文献源码（入库，仅忽略 pdf/rar/zip）
└── utils/                        上游参考实现（入库，仅忽略压缩包与二进制）
```

忽略策略按文件类型而非目录生效：`datasets/` 只提交 15 个 `.gitkeep` 占位以保留层级，11 GB 数据文件不入库；`references/`、`utils/` 的源码正常入库，仅排除 `pdf`、`rar`、`zip`、`npy`、`mat` 等大体积二进制。规则全文见 `.gitignore`。

---

## 5. 快速开始

需要 Python 3.10+，无需 GPU。

```bash
cd gb_feature_selection
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m gbfs demo --data data/demo --out runs/demo
```

`demo` 会自动生成合成数据（2,400 条、4 类、18 字段）、完成选择与评测，产物在 `runs/demo/summary.csv`、`fields.csv`、`trajectory.csv`。

**这份合成数据是夹具，不是方法的一部分。** `data_io.py demo` 只是用四个对数正态参数造出四类可分可混的流量画像，作用是让整条管线（准备 → 选列 → 冻结 → 评测 → 报告）在没有真实数据时也能跑通并复现。它既不模拟工业流量的字段冗余与会话结构，也不承担验证方法优劣的功能；对它做的任何排名都不应写进论文。方法与数据生成无关，可作用于任意带标签的连接级表格。

正式配置见 `configs/study.json`（10 种子、500 棵树）。完整命令表、外部基线（FSNID / SFS-GBC）接入方式、自定义数据准备流程见 `gb_feature_selection/README.md` 与 `START_HERE.md`。

---

## 6. 数据

主数据集 **X-IIoTID**，复验 **Edge-IIoTset**，两者为独立实验而非跨数据集迁移。数据不随仓库分发，需自行合法获取后按 `gb_feature_selection/docs/DATA.md` 接入。

划分必须按**会话 ID** 而非按样本：工业流量中同一会话的多条记录高度相关，随机划分会造成会话泄漏，使测试性能虚高。

---

## 7. 评测协议

| 项目 | 约定 |
|---|---|
| 预算 | \(B=\lvert S_{\mathrm{FSNID}}\rvert\)（若 FSNID 可多分类）或 \(B=5\) |
| 比较 | 所有方法输出同样大小的 \(S\)，同一分类器评估 |
| 划分 | 会话级，训练/验证/测试两两不相交 |
| 主指标 | Macro-F1 |
| 附加指标 | 各类召回、最少三个攻击类的平均召回、合并为正常/攻击后的攻击召回与误报率 |
| 重复 | 10 次划分/种子，报告 mean±std 并做配对检验 |
| 机制检验 | 去掉纯度指导、改同组数 K-means、取消冗余校正 |
| 搜索器对照 | \(B\le5\) 时用穷举或 beam search，检验贪心是否陷入局部最优 |

---

## 8. 已知限制

1. **无近似比保证。** 固定 \(GB(S)\) 时 \(a\mapsto I(a;Y\mid GB(S))\) 对候选集合次模，但跨步 \(GB(S)\) 随 \(S\) 变化，整体目标不次模，且最终指标是 Macro-F1 而非互信息。贪心的正当性只能来自同预算实验。
2. **增益不单调。** \(G(a\mid S)\) 可以随 \(S\) 增大而上升（存在 \(Y=a\oplus N\)、\(GB(S)=\Pi_N\) 的反例）。可单调的只有剩余熵 \(H(Y\mid GB(S))\)，停机判据必须基于它，不能用"增益不再增长"。
3. **粒化随机性。** 若球生成含随机初始化，\(G(a\mid S)\) 是随机变量，排序会抖动。须固定分裂规则或固定种子。
4. **漂移项未消除。** 见 §3，这是设计取舍而非缺陷，但需在实验中被测量。
5. **当前结果不支持优越性。** 见"状态"一节。
6. **预算省的是字段，不是算力。** 18→5 字段是 −72%，但 64 树下模型体积 255.7→259.8 KB（+1.6%）、推理 7.08→6.79 μs/行（−4.1%）：随机森林的预测成本由树数 × 深度决定，特征数只影响每次分裂的比较。选列本身另有 0.086 秒/种子的一次性开销。收益只在采集与解析侧，而这一层尚未测量。
7. **集成测试的划分不可用于排名。** `scripts/xiiotid_smoke.py` 按"相同向量"分组划分，把 RDOS 压到 train 14.6% / test 45.0%（3.09×），而 RDOS 是重复度最高的类（600 行 322 个唯一向量）。测试 Macro-F1 因此由"能否找回这一个类"决定，同一字段集只换森林种子即可在 0.692 与 0.966 之间跳变。脚本现已在占比偏移超过 2× 时告警，但划分本身仍需改成按类别分层。

---

## 9. 参考

- Xia, Wang, Gao, Lian, Kuai. *Granular-Ball Computing: An Efficient, Robust, and Interpretable Adaptive Multi-granularity Representation and Computation Method*, 2026.（记号与球表示的依据）
- SFS-GBC, IEEE TFS, 2026.
- GBDH-FS, IEEE TKDE.
- GBCFS: Open Continual Feature Selection via Granular-Ball Knowledge Transfer.
- Fuzzy Advantage Granular Ball Rough Set for Feature Selection via Deep Reinforcement Learning, IEEE TFS.
- Robust Semi-Supervised Feature Selection with Multi-Granularity Zentropy Modeling.
- Westphal et al. *FSNID*, KDD 2025. https://github.com/c-s-westphal/FSNID
- CMIM, JMLR 5, 2004.
- X-IIoTID、Edge-IIoTset 数据集说明。

---

## 许可

研究代码，未附开源许可。数据与参考文献代码的版权归各自作者，本仓库仅作研究引用。
