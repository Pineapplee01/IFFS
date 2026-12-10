# 课题一 项目背景

**课题名称：基于粒球局部条件增益的工业互联网入侵检测特征选择**

> 说明：本文档只写三件事——工业物联网背景、参考文献中的方法、本项目所解决问题的形式化。已有方法的不足与本项目的改进见 `materials/Motivation.md`；定理与命题的严格证明见 `materials/Formalization.md`；数据集细节见 `materials/X-IIoTID.md`，本文 §3 给出问题形式化。文中“字段”与“特征”同义，均指连接/会话记录中的一个可采集属性。

---

## 0. 结论先行

本课题的背景可以压缩成一句话：

> 工业侧的检测器只能在**固定字段预算**下工作，而特征选择要回答的不是“哪个字段全局最重要”，而是“给定已选字段后，候选字段还能提供多少新增类别信息”。

本章只建立这个问题本身：为什么预算是硬的、数据是什么形状、目标函数怎么写。为什么现有方法回答不了它，放到研究动机文档。

---

## 1. 工业物联网与流量侧入侵检测

### 1.1 IT/OT 融合扩大攻击面

工业互联网将传感器、PLC、SCADA、MES、边缘网关与云平台连接起来，使 OT 网络从相对封闭的专网走向 IP 化、无线化和云边协同。由此带来三个结构性变化：

1. **暴露面扩大**：原本隔离的工业控制网络与 IT 网络互通，攻击者可以从办公网、供应链、远程运维等路径进入 OT 侧。
2. **协议与设备约束强**：Modbus、MQTT、CoAP、OPC UA 等工业协议普遍存在认证、加密、固件更新和算力受限问题，很多设备无法部署重量级安全代理。
3. **攻击后果重**：工业入侵不仅是数据泄露，还可能导致产线停机、工艺参数篡改、设备损坏甚至安全事故。

在这一背景下，**流量侧入侵检测系统（NIDS）** 以旁路镜像/探针方式工作，不需要在设备上安装代理，是工业纵深防御中成本较低、非侵入性较强的一环。FSNID 的 Introduction 也指出，网络入侵检测是信息安全领域的核心问题之一，数据泄露的经济代价持续上升（其引用 IBM 2023 年数据：平均单次数据泄露成本约 445 万美元）[2]。

### 1.2 检测器的输入是连接/会话级字段

工业 NIDS 通常把原始 pcap 还原为连接/会话记录，再从记录中提取字段，例如：

- 五元组与协议类型、端口；
- 连接时长、包数、字节数；
- 包间隔的均值/方差/最小值/最大值；
- TCP 标志、窗口、重传等；
- 载荷长度、载荷熵、请求/响应模式等。

检测器（随机森林、GBDT、MLP 等）以字段向量为输入，输出正常或具体攻击类别。字段越多，模型表达越强，但代价也越明显：

- **采集成本**：镜像端口、探针、专用软件/硬件；
- **处理时延**：实时检测场景下，字段计算会引入延迟；
- **存储与算力**：边缘网关和现场设备资源有限；
- **隐私与合规**：部分载荷字段不宜长期采集；
- **被监测感**：在安全对抗中，减少采集面本身具有战略价值。

FSNID 把这些代价归纳为三类：数据获取可能昂贵、测量可能引入延迟、最小化测量在网络安全中具有战略意义[2]。因此，“全字段上模型”在工业现场往往不可行。

### 1.3 固定字段预算使特征选择成为可部署性的瓶颈

工业部署中，字段预算通常由以下因素共同决定：

- 协议解析器只暴露有限字段；
- 采集链路带宽/探针能力有限；
- 边缘设备算力/内存/实时性约束；
- 运维与审计希望模型输入可解释、可复核；
- 课题实验设计中的“同预算比较”要求各方法选择相同数量的字段。

这使问题从“从全特征集中剔除无关特征”转变为“**在硬预算 \(B\) 下选择一组互补字段**”。两者不同：前者可以保留大量弱相关字段，后者必须决定“哪些字段值得占用有限名额”。

### 1.4 本课题的问题设定

- **任务**：正常流量与已知攻击类型的多分类检测；二分类用于前期复现。
- **输入**：连接/会话级流量记录，包含异构的连续字段与离散字段。
- **约束**：最终检测器只使用入选的 \(B\) 个字段；各方法在同一预算下比较；数据划分需避免跨集合会话泄漏。
- **目标**：在预算 \(B\) 下最大化检测性能，重点关注 Macro-F1、少数类攻击召回与正常流量误报率。
- **核心度量**：给定已选字段 \(S\)，候选字段 \(X\) 的局部条件增益——在 \(S\) 定义的局部样本群内，\(X\) 带来的类别熵下降。

---

## 2. 参考文献中的方法

本节按方法家族介绍参考文献的**做法**。各方法的局限与相互差异在系统性的批判中讨论，见 `materials/Motivation.md` §3–§5。

### 2.1 全局过滤式特征选择

过滤式方法不依赖下游分类器，计算效率高，是 NID 场景中最常用的一类。

**（1）互信息/互信息最大化（MI/MIM）**：逐列计算 \(I(X_i;Y)\)，按与类别的互信息排序，选前 \(k\) 个。简单、可扩展、对非线性关系敏感。

**（2）mRMR**：在相关性最大化的同时惩罚冗余，目标可写成“最大相关—最小冗余”的折中。冗余项通常取成对互信息。

**（3）CMIM**：贪心准则为

\[
X^{*} = \arg\max_{X_i \notin S} \min_{X_j \in S} I(X_i;Y \mid X_j)
\]

依次考察“以单个已选字段为条件”的互信息，并用最小值抑制冗余[1]。

**（4）ReliefF、Fisher Score、LASSO、Shapley 值**：分别基于距离、类间/类内散度、线性稀疏化和博弈论分配。

### 2.2 面向 NID 的信息论方法：FSNID

FSNID（KDD 2025）是本课题最直接的对标方法。它的出发点是：PCA、LDA 等降维方法能把数据压缩成特征，但**无法评估特征对分类任务的相关性**，因此会保留大量无信息字段，既浪费资源又引入噪声[2]。

FSNID 把 NID 特征选择归纳为四个挑战：复杂度随字段数如何扩展、如何确定最终选多少字段、如何处理高度相关字段、如何把时序依赖纳入选择。

其核心度量是

\[
\Phi_{X_i;X \to Y} = H(Y \mid X \setminus X_i) - H(Y \mid X),
\]

即“把 \(X_i\) 加回全特征集 \(X\) 后，目标 \(Y\) 的不确定性下降多少”。计算上用神经函数近似（基于 Belghazi 等的互信息估计）估计该量；算法按顺序逐个剔除 \(\Phi=0\) 的字段，因此对字段数线性扩展并能自动确定子集大小；引入 LSTM 后还可把时间依赖纳入估计。

FSNID 在 TON-IoT、NSL-KDD、CIC-DDoS2019、UNSW-NB15、CICIDS17 上展示了“显著减少字段数而不降性能”的结果[2]。其“用条件熵语言描述新增信息”的思路对本课题有直接启发。

### 2.3 粒球计算与五篇代表性工作

**（1）粒球计算（GBC）**：用超球（粒球）而不是单个样本点表示数据。一个粒球由中心 \(c\)、半径 \(r\) 和样本子集构成；标签取球内多数类，纯度取多数类占比。生成时，不满足纯度/样本约束的球用 2-means/k-means 继续分裂，直到所有球满足约束。大球表示一致、粗粒度区域，小球表示复杂、细粒度边界；因此能自适应覆盖任意分布，避免全成对计算，对噪声和边界样本更稳健[3][6][7]。

**（2）GBNRS/GBRS：粒球 + 粗糙集**。把粒球引入邻域粗糙集，用粒球构造等价类/邻域，再以依赖度、正域等指标做属性约简；解决了传统邻域粗糙集需要网格搜索最优邻域半径、效率低的问题。

**（3）SFS-GBC：两阶段几何驱动框架**（IEEE TFS 2026）。第一阶段用粒度一致性（granularity consistency, GC）快速预筛所有字段；第二阶段用粒球的几何分布定义类内紧致性（ICC）和类间判别性（ICD），在前向搜索中评价字段子集；通过调节粒化参数从多粒度视角探索更优子集[3]。

**（4）GBDH-FS：粒球散度模糊粗糙超图**（IEEE TKDE 2026）。提出粒球散度模糊粗糙集（GBD-FRS）处理混合类型数据；用最小判别准则构造超图，以超图节点权重定义字段重要性；设计 Important Retaining（IR）与 Redundant Pruning（RP）策略，把特征选择转化为带动态权重更新的迭代加权最大覆盖问题[6]。

**（5）GBCFS：开放环境下的持续特征选择**（IEEE TKDE 2024）。用粒球构建知识库，分初始学习与开放学习两阶段：前者建立多粒度知识表示，后者识别未知类、更新知识库、迁移已有知识，并以“最小新增字段”的方式增强已选字段子集[7]。

**（6）模糊优势粒球粗糙集 + 深度强化学习**（IEEE TFS 2026）。用马氏距离优化半径、用样本聚合度与间距确定球心；引入特征偏好机制，定义粒球优势度并与纯度结合评价字段重要性；定义优势邻域熵为字段遍历提供顺序引导；用 DRL 的 Q-network 统一处理模糊样本[8]。

**（7）Ze-MGM：多粒度 zentropy 半监督特征选择**（IEEE TPAMI 2026）。提出多粒度 zentropy 建模框架、S2-Label 软标签策略和多粒度不确定性度量，在半监督范式下做特征选择，面向高维弱监督（HiDWS）数据[9]。

### 2.4 工业 IIoT 数据与评测

**（1）X-IIoTID**：面向工业物联网的连接无关、设备无关入侵检测数据集，覆盖多设备、多协议、多攻击类型，类别分布不均衡[4]。适合作为主数据集：字段类型和攻击类型贴近工业场景，类别不均衡可检验少数类召回。

**（2）Edge-IIoTset**：覆盖边缘/雾/云架构下的 Modbus、CoAP、MQTT 等工业协议，包含正常流量与多类攻击，特征维度较高（约 61 维、14 类攻击）[5]。适合作为独立复验数据集。

**（3）评测陷阱**：工业 NID 数据评测需特别注意四类问题：

- **会话泄漏**：随机按样本划分会让同一会话的记录同时出现在训练集和测试集，导致性能虚高；应按会话/时间划分。
- **类别不均衡**：accuracy 会被多数类主导，应报告 Macro-F1、各类召回率、少数类平均召回、攻击召回率与正常误报率。
- **预算不一致**：字段多的方法天然占优；必须在相同字段数下比较，并报告固定字段数下的性能曲线。
- **分布漂移**：工业流量存在周期性和概念漂移，单次随机划分不足以说明稳健性；应做多次配对重复和独立验证。

课题 PDF 对此已有明确设计：优先核查研究生复现 FSNID 时使用的数据、原始子类和划分索引；可追溯、类别覆盖充分且无跨集合会话泄漏时沿用原划分；否则从 X-IIoTID、Edge-IIoTset 等公开工业数据中确定主数据集与独立复验数据集。

---

## 3. 本项目解决的具体问题：形式化

### 3.1 符号表

| 符号 | 含义 |
|---|---|
| \(\mathcal{D}\) | 数据集 |
| \(n\) / \(d\) | 样本（连接/会话记录）数 / 字段数 |
| \(F=\{1,\dots,d\}\) | 字段全集 |
| \(S\subseteq F\) | 已选字段集合 |
| \(B\) | 字段预算，\(|S|\le B\) |
| \(x_i\) / \(y_i\) / \(s_i\) | 第 \(i\) 条会话记录 / 类别标签 / 会话 ID |
| \(f_\theta^{(S)}\) | 只用字段 \(S\) 训练的检测器 |
| \(L(\cdot,\cdot)\) / \(H(\cdot)\) | 分类损失 / 熵 |
| \(b\) / \(\tau\) / \(n_{\min}\) | 粒球 / 纯度阈值 / 粒球最小样本数 |
| \(G(X\mid S)\) | 候选字段 \(X\) 的局部条件增益 |
| \(R(X\mid S)\) | 冗余校正后的排序分数 |

### 3.2 记录、字段与标签

设原始数据为

\[
\mathcal{D}=\{(x_i,y_i,s_i)\}_{i=1}^{n},
\qquad
x_i=(x_i^{\mathrm{cont}},x_i^{\mathrm{cat}}),
\qquad
y_i\in\{0,1,\dots,C\},
\]

其中 \(x_i^{\mathrm{cont}}\) 为连续字段（时长、包数、字节数、包间隔统计量等），\(x_i^{\mathrm{cat}}\) 为离散字段（协议类型、TCP 标志、端口类别等）；\(y_i=0\) 表示正常流量，\(1,\dots,C\) 表示已知攻击类型；\(s_i\) 是会话 ID，用于会话级划分。

二分类复现时定义 \(\tilde{y}_i=\mathbf{1}[y_i\neq 0]\)。

对类别字段做编码 \(\phi(\cdot)\)（one-hot、有序编码或目标编码，需在训练集上拟合），得到数值向量 \(x_i=[x_i^{\mathrm{cont}},\phi(x_i^{\mathrm{cat}})]\in\mathbb{R}^{d}\)，写作矩阵形式

\[
\mathbf{X}\in\mathbb{R}^{n\times d},
\qquad
\mathbf{y}\in\{0,1,\dots,C\}^{n},
\qquad
\mathbf{X}_{S}=\mathbf{X}_{:,S}\in\mathbb{R}^{n\times |S|}.
\]

> 编码、缺失值填充、标准化都只能在训练集上拟合，再应用到验证/测试集，避免信息泄漏。

### 3.3 会话级划分

将数据集划分为训练、验证、测试三部分：

\[
\mathcal{D}=\mathcal{D}_{\mathrm{tr}}\cup\mathcal{D}_{\mathrm{va}}\cup\mathcal{D}_{\mathrm{te}},
\]

三者两两不相交，且会话 ID 也不相交：

\[
\mathcal{S}(\mathcal{D}_{\mathrm{tr}})\cap\mathcal{S}(\mathcal{D}_{\mathrm{va}})=\emptyset,\quad
\mathcal{S}(\mathcal{D}_{\mathrm{tr}})\cap\mathcal{S}(\mathcal{D}_{\mathrm{te}})=\emptyset,\quad
\mathcal{S}(\mathcal{D}_{\mathrm{va}})\cap\mathcal{S}(\mathcal{D}_{\mathrm{te}})=\emptyset .
\]

工业流量中同一会话/同一攻击活动的多条记录高度相关，按样本随机划分会导致**会话泄漏**，使测试性能虚高。

### 3.4 主数据集、复验数据集与字段预算

\[
\mathcal{D}^{\mathrm{main}}=\text{X-IIoTID},
\qquad
\mathcal{D}^{\mathrm{rep}}=\text{Edge-IIoTset}.
\]

两者是**独立实验**，不是跨数据集迁移：在主数据集上完成主比较，在复验数据集上重复同一套流程检验结论稳定性；若研究生复现 FSNID 的数据、原始子类和划分索引可追溯、类别覆盖充分且无跨集合会话泄漏，则优先沿用该划分。

字段预算的确定方式：

\[
B=
\begin{cases}
|S_{\mathrm{FSNID}}|, & \text{若 FSNID 的原评分定义可用于多分类},\\
5, & \text{若必须修改 FSNID 原算法}.
\end{cases}
\]

### 3.5 理想目标：预算约束下的双层优化

项目最终关心的是：在预算 \(B\) 下，选出的字段子集 \(S\) 训练出的检测器在验证集上性能最好。

\[
S^{*}=
\arg\max_{\substack{S\subseteq F\\ |S|\le B}}
\ \mathrm{MacroF1}
\left(
f_{\theta^{*}(S)}^{(S)};\mathcal{D}_{\mathrm{va}}
\right),
\]

其中内层是分类器训练：

\[
\theta^{*}(S)=
\arg\min_{\theta}
\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}
\sum_{(x_i,y_i)\in\mathcal{D}_{\mathrm{tr}}}
L\left(
f_{\theta}^{(S)}(x_{i,S}),
y_i
\right).
\]

这是一个**双层优化**：外层是离散子集选择，组合复杂度为 \(\binom{d}{B}\)；内层在选定字段上训练分类器参数 \(\theta\)。分类损失通常取交叉熵 \(L_{\mathrm{CE}}(f,y)=-\log f_y\)。

等价的风险形式：

\[
S^{*}=
\arg\min_{\substack{S\subseteq F\\ |S|\le B}}
\ \mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{va}}}
\left[
L_{\mathrm{CE}}
\left(
f_{\theta^{*}(S)}^{(S)}(x_{S}),
y
\right)
\right].
\]

Macro-F1 对类别不均衡更稳健，因此以它为主指标：

\[
\mathrm{MacroF1}
=
\frac{1}{C+1}
\sum_{c=0}^{C}
\frac{2P_cR_c}{P_c+R_c}.
\]

此外报告各类召回率、训练期样本最少的三个攻击类的平均召回率、以及将预测合并为正常/攻击后的攻击召回率与正常误报率。

### 3.6 计算代理：局部条件增益贪心

上述双层优化不可直接求解：外层离散组合搜索，内层每次都要重训分类器，计算量不可接受。因此采用**过滤式代理准则**：

\[
S_1=\{X_1\},
\qquad
X_1=\arg\max_{X\in F} I(X;Y),
\]

\[
X_{t+1}=
\arg\max_{X\in F\setminus S_t}
R(X\mid S_t),
\qquad
S_{t+1}=S_t\cup\{X_{t+1}\},
\]

直到 \(|S_t|=B\)。其中 \(R\) 的定义、为什么采用它、以及它与现有准则的差别，是研究动机文档的主题。

> **关键区别**：外层理想目标用 Macro-F1 评价；实际选择用局部条件增益作为代理。代理准则不需要反复训练分类器，计算可行；最终必须用同预算的 Macro-F1 实验验证代理是否有效。

### 3.7 为什么不是 \(f(x)-y\) 形式

| 形式 | 是否适用 | 原因 |
|---|---|---|
| 回归残差 \(\min\sum_i\|f(x_{i,S})-y_i\|^2\) | 否 | 本项目标签是离散类别，不是实数 |
| one-hot + MSE（Brier 分数） | 可写但非首选 | 不如交叉熵/Macro-F1 贴合检测任务 |
| 交叉熵 \(\min\sum_i-\log f_{\theta,y_i}(x_{i,S})\) | 是 | 多分类标准形式 |
| 直接优化 \(\min_S\) | 否 | 字段选择是离散集合优化，目标对 \(S\) 不可微，\(\binom{d}{B}\) 组合搜索不可行 |

因此最准确的一句话目标是 §3.5 的双层优化式，而**不是** \(\min_S\sum_i(f(x_{i,S})-y_i)^2\)。

### 3.8 必须由实现固定的细节

以下细节课题 PDF 未完全指定，写成论文/实验方案时必须明确：

1. 连续字段在球内的分组方式（等频分箱、阈值扫描、有序二分、分位数编码）；
2. 纯度阈值 \(\tau\) 与最小样本数 \(n_{\min}\)，需做敏感性分析；
3. 类别字段的编码与距离（one-hot 欧氏距离是否合适，是否需要 Gower 距离）；
4. 类别不平衡处理（class weight、重采样，或只通过 Macro-F1 评价）；
5. 粒球半径定义（平均距离还是最大距离）；
6. 预算 \(B\) 的确定方式，两种预算下的结论应分别报告。

---

## 4. 与课题 PDF 的对应

| 实验设计 | 形式化对应 |
|---|---|
| 固定字段预算 | \(|S|\le B\)，\(B=|S_{\mathrm{FSNID}}|\) 或 \(B=5\) |
| 同预算比较 | 所有方法输出同样大小的 \(S\)，用同一分类器评估 |
| 会话级划分 | \(\mathcal{S}(\mathcal{D}_{\mathrm{tr}})\cap\mathcal{S}(\mathcal{D}_{\mathrm{va}})=\emptyset\) 等 |
| 主数据集/复验 | \(\mathcal{D}^{\mathrm{main}}=\text{X-IIoTID}\)，\(\mathcal{D}^{\mathrm{rep}}=\text{Edge-IIoTset}\) |
| Macro-F1 为主 | \(\mathrm{MacroF1}=\frac{1}{C+1}\sum_c\frac{2P_cR_c}{P_c+R_c}\) |
| 少数类召回 | 对样本最少的三个攻击类分别计算 \(R_c\) 后取平均 |
| 攻击召回/误报率 | 将预测合并为正常/攻击后的二分类指标 |
| 十次配对重复 | 对 10 次划分/种子计算 mean ± std，并做配对检验 |

---

## 5. 参考文献

[1] Fleuret F. Fast Binary Feature Selection with Conditional Mutual Information. Journal of Machine Learning Research, 2004, 5: 1531–1555.

[2] Westphal C, Hailes S, Musolesi M. Feature Selection for Network Intrusion Detection. KDD, 2025: 1599–1610.（核对版本：arXiv:2411.11603）

[3] Xu H, Qian J, Yan S, et al. Supervised Feature Selection Guided by Granular-Ball Computing: A Two-Stage Geometry-Driven Framework. IEEE Transactions on Fuzzy Systems, 2026, 34(8): 2556–2570.

[4] Al-Hawawreh M, Sitnikova E, Aboutorab N. X-IIoTID: A Connectivity-Agnostic and Device-Agnostic Intrusion Data Set for Industrial Internet of Things. IEEE Internet of Things Journal, 2022, 9(5): 3962–3977.

[5] Ferrag M A, Friha O, Hamouda D, et al. Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning. IEEE Access, 2022, 10: 40281–40306.

[6] Li Y, Yang L, Sang B, et al. An Efficient Feature Selection Method Using the Granular-Ball Divergence-Based Fuzzy Rough Hypergraph. IEEE Transactions on Knowledge and Data Engineering, 2026, 38(10).

[7] Cao X, Yang X, Xia S, et al. Open Continual Feature Selection via Granular-Ball Knowledge Transfer. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(12).

[8] Liang H, Cao Y, An Y, et al. Fuzzy Advantage Granular Ball Rough Set for Feature Selection via Deep Reinforcement Learning. IEEE Transactions on Fuzzy Systems, 2026, 34(5).

[9] Yuan K, Miao D, Ding W, et al. Robust Semi-Supervised Feature Selection With Multi-Granularity Zentropy Modeling. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026, 48(4).

[10] Xia S, Wang G, Gao X, Lian X, Kuai H. Granular-Ball Computing: An Efficient, Robust, and Interpretable Adaptive Multi-granularity Representation and Computation Method. arXiv:2304.11171v5, 2026.（粒球算法通用框架来源）
