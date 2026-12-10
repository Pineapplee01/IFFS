# 课题一 参考文献的数据集、实验与指标分析

> 分析范围：`materials` 中五篇粒球特征选择论文（SFS-GBC、GBDH-FS、GBCFS、FGFSD、Ze-MGM），加上课题 PDF 引用的 CMIM、FSNID 两篇方法论文，以及 X-IIoTID、Edge-IIoTset 两篇数据论文。数据集规模、实验设置与指标均取自各论文原文（表号已标注）；FSNID 以 arXiv:2411.11603v1 为准，X-IIoTID 以作者 GitHub 数据说明为准，Edge-IIoTset 以 IEEE DataPort 数据说明为准。

---

## 0. 结论先行

三条判断：

1. **数据集：这九篇参考文献的证据全部落在通用数据上。** 五篇粒球论文分别使用 20、25、15、20、16 个数据集，来源为 UCI、ASU、OpenML、KEEL；没有一篇使用工业 IIoT 流量数据。九篇文献中唯一的 NID 证据来自 FSNID 的 5 个通用 NID/IoT 数据集（TON-IoT、NSL-KDD、CIC-DDoS2019、UNSW-NB15、CIC-IDS17），不含 X-IIoTID、Edge-IIoTset。需要说明：这只是"这九篇"的范围；粒球计算已进入工业 IIoT 检测（如 GBIFS, IEEE TFS 2026），NID 社区也有大量在 X-IIoTID/Edge-IIoTset 上做特征选择的工作，空白在于"粒球特征选择 × 工业 IIoT × 固定预算"这一组合。
2. **实验：模板统一，但缺两类关键对照。** 五篇粒球论文都采用"多分类器分类性能 + 消融/变体 + 参数敏感性 + 效率 + 统计检验"的模板；没有一篇在固定字段预算下做同预算比较，也没有一篇按真实会话/时间戳划分数据（GBCFS 的"动态场景"是按类别比例模拟的数据流，不是会话级划分）。
3. **指标：ACC 主导，Macro-F1 与少数类召回缺位。** ACC（或其等价错误率）是共同主指标；F1 只在 FSNID、GBCFS、FGFSD 出现；FPR 只在 FSNID 出现；Macro-F1、少数类攻击召回、正常/攻击合并后的攻击召回率与误报率，在九篇中均未系统报告。

因此，课题一在 X-IIoTID/Edge-IIoTset 上做"同预算、会话级划分、Macro-F1 为主 + 少数类召回 + 误报率"的评测，不是对既有实验的重复，而是补上现有文献没有覆盖的评测维度。

---

## 1. 总览

| 文献 | 类型 | 数据集（数量与来源） | 主要实验 | 指标 | 解决的问题 |
|---|---|---|---|---|---|
| [1] CMIM, JMLR 2004 | 过滤式方法 | 2 个：人脸/背景图像（43,904 个二值特征）；DOROTHEA（1,909×139,351，采样至 2,500） | 与 MIM/C4.5/随机/AdaBoost 对比；4 类分类器；噪声鲁棒性；快速实现速度 | 错误率、平衡错误率、运行时间 | 用"条件于单个已选特征"的贪心准则快速选出一组两两弱相关且各自有信息的特征 |
| [2] FSNID, KDD 2025 | NID 信息论方法 | 5 个：TON-IoT、NSL-KDD、CIC-DDoS2019、UNSW-NB15、CIC-IDS17；附录 Bot-IoT；合成 500 维 | 与 PI/LASSO/UMFI/MIFA/CLM 对比；LSTM 时序变体；扩展性 | 保留特征比例、ACC、FPR、F1、top-3 特征间 MI、运行时间 | 用 \(\Phi=H(Y\mid X\setminus X_i)-H(Y\mid X)\) 的神经近似剔除无信息特征，线性扩展并自动定长 |
| [3] SFS-GBC, TFS 2026 | 粒球两阶段 | 20 个 UCI/ASU | 与 5 个 SOTA 对比（KNN/CART/GNB，10-fold×3）；消融；参数敏感性；Friedman/Nemenyi | ACC±SD、特征数、复杂度、统计检验 | 用 GC 粗筛 + ICC/ICD 几何精评，把评价从样本点提升到粒球流形 |
| [6] GBDH-FS, TKDE 2026 | 粒球超图 | 25 个 UCI/OpenML/ASU | 与 12 个方法对比（KNN/NB/CART/SVM）；增量/运行时间/收敛；统计检验；参数敏感性 | ACC±SD、特征数、运行时间、收敛、平均排名 | 用 GBD-FRS + 超图 + IR/RP 剪枝处理高阶相关并提升高维效率 |
| [7] GBCFS, TKDE 2024 | 粒球持续选择 | 15 个 UCI | 4 种动态场景；与 Allfeatures/NSI/3WS-RAR/GIRM 对比；3 分类器；F1；4 种异常检测器；t-SNE；效率 | ACC、F1、异常检测准确率、运行时间 | 用粒球知识库与知识迁移实现开放环境下的持续特征选择，最小新增字段 |
| [8] FGFSD, TFS 2026 | 粒球粗糙集 + DRL | 20 个（10 高维小样本 + 10 低维大样本） | 与 7 个 GBFS + 7 个 CFS 对比（KNN/SVM，10-fold）；噪声/缺失标签；FSR/CER；Friedman；参数敏感性 | ma、fn、mp、F1、FSR、CER | 马氏距离定半径、聚合度/间距定球心、特征偏好优势度、DRL 处理模糊样本 |
| [9] Ze-MGM, TPAMI 2026 | 多粒度 zentropy | 16 个 UCI/公开 + 4 个 KEEL 长尾 | 标签学习对比（缺失 10–90%）；特征选择对比（9 基线，KNN/DT，20/40/60%）；长尾；运行时间；t-SNE；Friedman/Nemenyi | ACC、特征数、运行时间、平均排名 | S2-Label 软标签 + 多粒度 zentropy + 内外临界度量，解决弱监督不确定性 |
| [4] X-IIoTID, IoT-J 2022 | 数据集 | 820,834 条、68 特征、3 级标签、18 类攻击 | 数据集构建与基线检测评估 | 常规分类指标（数据集论文） | 提供连接/设备无关的工业 IIoT 多源入侵数据 |
| [5] Edge-IIoTset, Access 2022 | 数据集 | 61 特征（1176 候选）、14 类攻击、7 层试验床 | 集中式/联邦学习下 ML/DL 基线 | 常规分类指标（数据集论文） | 提供边缘/雾/云架构下的工业协议入侵数据 |

---

## 2. 逐篇分析

### 2.1 CMIM（Fleuret, JMLR 2004）

**动机.** 高维二值特征（图像边缘、分子指纹）下，逐列互信息排序会反复选中高度相关的特征；而包装式方法（boosting/SVM 特征选择）计算代价高。需要一个"既快又能抑制两两冗余"的过滤式准则。放到课题一的语境里，这正是"全局 MI 会给同一条信息的多个副本重复计分"的最早形式化。

**做法.** 贪心选择

\[
X^{*}=\arg\max_{X_i\notin S}\ \min_{X_j\in S} I(X_i;Y\mid X_j),
\]

每轮只条件于一个已选特征，用条件互信息的快速估计避免估计全联合分布。

**数据集.** ① 人脸/背景图像分类：28×28 灰度块，43,904 个二值边缘特征，每轮 500 训练/500 测试，25 轮；② DOROTHEA（KDD-Cup 2001 / NIPS 2003 特征选择挑战）：1,909 个化合物、139,351 个二值特征（为让对比方法可运行，随机采样至 2,500），42 正/1,867 负，25 轮交叉验证。

**实验.** CMIM 与 MIM、C4.5、随机选择、AdaBoost（作为选择器）对比；接 NB、kNN、Gaussian SVM、perceptron 四类分类器；噪声训练数据鲁棒性；快速实现与朴素实现的速度对比。

**指标.** 测试错误率（含标准差）、平衡错误率（DOROTHEA 不平衡）、运行时间。

**解决了什么.** 把"条件互信息"变成可扩展的过滤式选择准则：50 个特征即可接近 boosting/SVM 的错误率；在 40,000 维、500 样本上达到十分之一秒级。

**没解决什么.** 条件只到单个已选字段，无法表达多个已选字段的联合条件（XOR 型协同会漏选）；没有预算概念；没有局部样本群；数据是图像/分子二值特征，不是流量字段。

**与课题一的关系.** CMIM 是"最小剩余增益"冗余校正的思想来源（`min` 结构）；课题一把条件对象从"单个字段的全局条件"换成"全部已选字段的局部球 + 每个字段的球内分组"，并用硬预算替代"选到多少个算多少个"。

---

### 2.2 FSNID（Westphal, Hailes, Musolesi, KDD 2025）

**动机.** NID 中常用 PCA/LDA 降维，但降维不能评估特征对分类任务的相关性，导致大量无信息特征被保留：模型要处理不必要的数据、消耗资源，噪声还会损害检测。FSNID 进一步把 NID 特征选择归纳为四个挑战：复杂度、长度 \(k\)、冗余、时间依赖。

**做法.** 以

\[
\Phi_{X_i;X\to Y}=H(Y\mid X\setminus X_i)-H(Y\mid X)
\]

度量"把 \(X_i\) 加回全特征集后不确定性下降多少"，用神经函数近似估计；按顺序剔除 \(\Phi=0\) 的特征；LSTM 版本把时序依赖纳入估计。

**数据集.** TON-IoT、NSL-KDD、CIC-DDoS2019、UNSW-NB15、CIC-IDS17；附录 Bot-IoT；合成数据（500 个独立二值特征）用于扩展性实验。划分：有原始划分则沿用，否则 80:20。

**实验.** ① 特征选择性能：与 PI、LASSO、UMFI、MIFA、CLM 对比，并设"与 FSNID 同规模的随机特征集"基线；② 时序变体：vanilla vs LSTM-FSNID，在 UNSW-NB15、CIC-IDS17 上；③ 计算成本：合成数据上运行时间随特征数的变化；④ 附录 Bot-IoT。

**指标.** 保留特征比例、分类准确率、FPR、F1、top-3 特征两两互信息（冗余）、运行时间；5 次运行、95% 置信区间。

**解决了什么.** 把 NID 特征选择写成"全特征集上的条件熵下降"，实现线性扩展、自动确定子集大小，并能把时间依赖纳入；在 5 个数据集上显著减少特征数而保持性能。

**没解决什么.** 剔除式而非预算前向；条件是"全特征集去掉一个"，不是"已选字段的局部群"；数据不含工业 IIoT；没有报告少数类召回；神经互信息估计的方差与调参成本未系统处理。

**与课题一的关系.** FSNID 是最直接的对标方法，也是"条件熵语言"的合法性来源；课题一在三个维度上与其区分：预算（硬预算 vs 自动定长）、条件（局部球 vs 全特征 leave-one-out）、评测（工业 IIoT + 少数类 vs 通用 NID）。

---

### 2.3 SFS-GBC（Xu et al., IEEE TFS 2026）

**动机.** 多数过滤式方法依赖单一评价指标，忽略数据的几何分布；传统点对点评价需要全相似/距离矩阵，复杂度 \(O(n^2)\)，对噪声、离群点和边界模糊敏感；已有 GBC 特征选择虽然用粒球构造等价类加速计算，但最终评价仍回退到粗糙集依赖度或模糊互信息，粒球的几何性质在评价阶段被大量丢弃。

**做法.** 两阶段：Stage 1 用粒度一致性 GC 快速预筛所有字段；Stage 2 用粒球的类内紧致性 ICC 与类间判别性 ICD 做前向搜索；多粒度参数 \(\sigma\) 扫描。

**数据集.** 20 个 UCI/ASU 基准：ALLAML、Biodegradation、Cancer、Cervical Cancer Behavior Risk、Connectionist Bench、GLIOMA、Hepatitis C Virus、Image Segmentation、Image Segmentation-bg、Musk1、Optical Digits、ORL、Prostate、SPECTF Heart、TOX-171、warpAR10P、warpPIE10P、Waveform、Wine、Yale。规模从 50×4433（GLIOMA）到 5620×64（Digits），类别 2–40。

**实验.** ① 主比较：vs DRFFS、FSFrMI、IFSNR、KND-UFS、MRNG，KNN(k=5)/CART(depth=10)/GNB，10-fold 交叉验证重复 3 次（30 次）；② 消融：Full vs NoGC vs GCOnly，5 个数据集（Connectionist、Wine、Musk、Cancer、Cervical）；③ 参数敏感性：\(\lambda\)、\(\sigma\)、\(\alpha\)；④ Friedman + Nemenyi（k=6, N=20）。

**指标.** 分类准确率 ACC（mean±SD）、平均选中特征数、计算复杂度、统计检验（Friedman/Nemenyi/CD）。

**结果要点.** KNN 89.59%、CART 81.99%、GNB 83.80%，总体 85.13% vs 次优 DRFFS 81.21%；平均特征数 6.47；消融中 NoGC 仅选 1.20 个特征、ACC 0.6817，GCOnly 在同等特征数下 0.8560 vs Full 0.8795。

**解决了什么.** 把评价从"样本点"提升到"粒球流形"，用几何紧致性/可分性替代单一统计指标，兼顾 \(O(n^2)\) 预筛与 \(O(|GBS|^2)\) 精评的效率。

**没解决什么.** 评价是几何量，不是球内条件熵；前向搜索 + 阈值停止，不是固定预算；数据是通用表格，没有工业 NID；两阶段设计增加复杂度。

**与课题一的关系.** 课题一继承其"纯度引导粒球分裂 + 前向搜索"，但把评价量换成球内类别熵下降，并把停止条件改成硬预算 \(B\)。

---

### 2.4 GBDH-FS（Li et al., IEEE TKDE 2026）

**动机.** 现有 GBC 特征选择每轮需要遍历所有剩余特征、反复生成粒球，高维下效率低；多数方法忽略特征之间的高阶相关性。

**做法.** 粒球散度模糊粗糙集（GBD-FRS）+ 最小判别准则构造超图 + 超边权重定义字段重要性 + Important Retaining（IR）/Redundant Pruning（RP）把选择转化为迭代加权最大覆盖。

**数据集.** 25 个 UCI/OpenML/ASU：Ecoli、Glass、WPBC、Parkinson's Disease Classification、Parkinson's Disease、Seismic、SPECTF Heart、Spect、WDBC、Lung Cancer、Lymphography、Cardiotocography、Leukemia、Lung、More Protein Expression、warpAR10P、warpPIE10P、Yale、ORL、Lung_discrete、Hepatitis、Soybean、Thyroid、SMK_CAN_187、Internet Advertisements。含数值/类别/混合类型，规模从 32×56 到 3279×1558。

**实验.** ① 分类性能：vs FARNeM、FRDMAR、FRFS、GFAR、GBNRS、GBRS、mRMR、ReliefF、LASSOU、LASSOH、Inf-FSs、SSHT-FS（12 个），KNN/NB/CART/SVM，10-fold CV；② 效率：IA 数据集上样本/特征 20%→100% 增量实验；11 个高维/大规模数据集的运行时间；IR/RP 收敛性；③ 统计检验：Friedman/Nemenyi/Wilcoxon；④ 参数敏感性：min_samples、\(\lambda\)。

**指标.** 平均准确率±SD、选中特征数、运行时间、收敛曲线、平均排名。

**结果要点.** 25 个数据集上 KNN/NB/CART/SVM 平均 86.44/83.58/84.74/88.92%，分别在 18/18/19/19 个数据集上第一。

**解决了什么.** 用超图承载高阶相关，用 IR/RP 剪枝控制规模，在保持分类性能的同时显著改善高维效率与收敛性。

**没解决什么.** 字段重要性来自超图权重/近似算子，不是球内条件熵；约简式停止，不是硬预算；数据为通用表格；建图成本仍随样本对数量增长。

**与课题一的关系.** 课题一借鉴其"多粒度 + 冗余/高阶关系 + 逐轮剪枝"的效率意识，但评价对象从"超边覆盖"换成"球内候选字段的熵下降"。

---

### 2.5 GBCFS（Cao et al., IEEE TKDE 2024）

**动机.** 开放环境中未知类别不断出现，传统特征选择假设训练前所有类别已知；保留全部历史数据成本高、隐私约束下不可行；用新数据更新模型又会灾难性遗忘。

**做法.** 粒球知识库 \(KB=\{G,S_0\}\) + 初始学习/开放学习两阶段；识别未知类、更新知识库、迁移已有知识，以"最小新增字段"增强已选子集。

**数据集.** 15 个 UCI：Zoo、Lymphography、Glass、Heart2、Soybean、Anneal、Derm、Vehicle、Segmentation、Pendigits、Dry-Bean、Letter、Shuttle、Sensorless、Har；规模 101×16 到 165,632×18，类别 4–18。

**实验.** ① 4 种动态场景：初始类比例 30%/60% × 新增 10%/40%；② vs Allfeatures、NSI、3WS-RAR、GIRM；两种粒球模型 GBNRS/HNRS；③ 分类：kNN/SVM/DT；④ F1（kNN，箱线图）；⑤ 异常检测：Robust Covariance、One-Class SVM、Isolation Forest、LOF；⑥ t-SNE（Derm）；⑦ 效率：Soybean/Pendigits/Letter/Sensorless，10 次重复。

**指标.** 分类准确率（10-fold，±SD）、F1、异常检测准确率、平均运行时间。

**结果要点.** 多数数据集上优于静态基线；GBNRS 在 Sensorless 上从近 10,000 秒降到约 1,300 秒；One-Class SVM 上提升最明显。

**解决了什么.** 把特征选择从"一次性静态"扩展到"开放环境持续"，用知识迁移避免重算，用最小新增字段控制更新成本。

**没解决什么.** 面向未知类/开放环境，目标是约简/最小新增，不是固定预算下的局部条件增益；数据为通用 UCI；没有工业协议字段；异常检测只是下游验证，不是主指标。

**与课题一的关系.** 课题一不处理"未知类"，但借鉴其"字段集合随数据变化而增量更新"的部署视角；更重要的是，它说明"约简"与"预算"不是同一个约束（见形式化文档命题 4）。

---

### 2.6 FGFSD（Liang et al., IEEE TFS 2026）

**动机.** 已有粒球粗糙集有三个问题：粒球初始化过于随机、忽略样本关系导致样本损失；忽略特征偏好导致冗余；对球内模糊样本和边界模糊样本缺乏统一处理，正域不稳定。

**做法.** 马氏距离优化半径、样本聚合度与间距确定球心；特征偏好机制定义粒球优势度；优势邻域熵引导字段遍历；DRL 的 Q-network 判断模糊样本类别归属。

**数据集.** 20 个，10 个高维小样本（Yale、warpAR10P、Lung Cancer、ALL_AML、Leukemia1/2/3、Brain Tumor1/2、Prostate）+ 10 个低维大样本（Hepatitis、Wine、Heart1、Heart2、Horse、Wdbc、Credit、Anneal、German、Waveform）。

**实验.** ① vs 7 个 GBFS（FN-VPGBR、GBFRD、FGBRS、GBFSL、FCPFS、FGBERS、GBFSO）+ 7 个 CFS（FNGCE、TFSFB、SPESI、FNIB、BIBE、TSFNFR、PNMIPSI）；KNN(k=10)/SVM；10-fold CV；② 鲁棒性：10% 标签翻转 + 10% 样本模糊化；③ FSR/CER（20 次运行）；④ Friedman；⑤ 参数敏感性：纯度阈值 pt、模糊样本比例 fr。

**指标.** 平均准确率 ma、特征数 fn、平均精确率 mp、F1、特征选择率 FSR、分类错误率 CER。

**结果要点.** 低维数据特征缩减约 65%，高维最高 99.6%；多数数据集上 ma/mp/F1 领先，且标准差多在 0.03–0.05。

**解决了什么.** 把"特征偏好"和"模糊样本"纳入粒球粗糙集，用 DRL 处理边界模糊样本，提升正域稳定性与选择鲁棒性。

**没解决什么.** 评价仍是优势度+纯度+邻域熵，不是球内条件熵；DRL 增加训练复杂度；数据为通用表格；没有预算约束与工业 NID 评测。

**与课题一的关系.** 课题一借鉴其"用熵引导字段顺序"和"处理模糊/边界样本"的意识；但课题一的熵是"球内类别熵"，不是"优势邻域熵"，且不引入 DRL。

---

### 2.7 Ze-MGM（Yuan et al., IEEE TPAMI 2026）

**动机.** 高维弱监督（HiDWS）数据中，半监督特征选择对无标签数据质量敏感、建模不确定性大；现有不确定性建模往往依赖特定假设（粗糙集近似精度、D-S 信度/似然、概率图置信区间），且多在单一粒度上建模。

**做法.** S2-Label 软标签策略 + 多粒度 zentropy 建模框架 + 多粒度不确定性度量；用内外临界度量做约简。

**数据集.** 16 个 UCI/公开基准：Arthritis、Cardiotocography、Climate Model Simulation Crashes、Colon、Glioma、Leukemia、Lymphography、Mice Protein Expression、Nursery、Parkinson、South German Credit、Spectheart、Thyroid、WarpAR10P、Wdbc、Wine Quality White；另 4 个 KEEL 长尾数据集：Autos、Landsat、Lungsmail、Page。

**实验.** ① 标签学习：vs FDC、CUK，缺失标签 10%–90%（每 10% 一档）；② 特征选择：vs FSDK、SFS、Inf-FS、RRPC、HSFSGU、FScNCE、SPCA、MsFSVE、FSZE（9 个），KNN(k=3)/DT，20%/40%/60% 缺失标签；③ 长尾数据；④ 运行时间；⑤ t-SNE；⑥ Friedman/Nemenyi。

**指标.** 分类准确率、选中特征数、运行时间、平均排名。

**解决了什么.** 用软标签降低无标签数据质量的影响，用多粒度 zentropy 统一刻画"标签粒度—决策粒度—对象粒度"的不确定性，在缺失标签与长尾场景下保持选择稳定。

**没解决什么.** 面向标签缺失/弱监督，不是工业 NID 的固定预算；评价是 zentropy 约简；数据为通用表格；没有会话泄漏/概念漂移的处理。

**与课题一的关系.** 课题一的"球内类别熵"与 zentropy 同属熵族，但 zentropy 是多粒度不确定性聚合，课题一是"给定已选字段后的候选字段条件增益"；两者回答的问题不同。

---

### 2.8 数据论文：X-IIoTID 与 Edge-IIoTset

**X-IIoTID（IEEE IoT-J 2022）.** 最终版本 820,834 条记录（421,417 正常 / 399,417 攻击），68 个特征，三级标签（正常/攻击、子类、子子类），18 类攻击覆盖侦察、武器化、利用、横向移动、命令控制与数据外泄、篡改/勒索/拒绝服务等阶段。特征是 connectivity-agnostic、device-agnostic 的，来源包括网络流量、系统日志、应用日志、设备资源（CPU、I/O、内存）和商业 IDS（OSSEC、Zeek/Bro）告警。类别分布不均衡，适合检验少数类召回。

**Edge-IIoTset（IEEE Access 2022）.** 七层试验床（云、NFV、区块链、雾、SDN、边缘、感知），10 类以上 IoT 设备，覆盖 Modbus TCP/IP、MQTT、CoAP 等工业协议；从 1,176 个候选特征中筛选出 61 个高相关特征，包含 14 类攻击、归为 5 大类威胁（DoS/DDoS、信息收集、中间人、注入、恶意软件）；提供 ML 与 DNN 两个版本，论文在集中式与联邦学习两种模式下评估传统 ML 与深度学习基线。

**对课题一的意义.** 这两篇不是方法论文，价值在"数据与评测协议"：多源异构、类别不均衡、协议多样、含真实工业设备。但它们没有定义"固定字段预算下的选择协议"，也没有给出会话级划分标准。课题一需要在它们之上自行定义预算、划分和指标口径，而不能直接照搬论文里的实验设置。

---

## 3. 横向对比

### 3.1 数据集层面

| 论文 | 数量 | 来源 | 规模范围 | 类别数 | 数据类型 | 是否 NID/IIoT |
|---|---|---|---|---|---|---|
| CMIM | 2 | 自建图像 + NIPS 2003 | 500/轮；1,909 化合物 | 2 | 二值 | 否 |
| FSNID | 5+1 | 通用 NID/IoT | 未在正文给出 | 二分类（攻击/正常） | 流量 | 是（通用 NID） |
| SFS-GBC | 20 | UCI/ASU | 50×4433 – 5620×64 | 2–40 | 数值为主 | 否 |
| GBDH-FS | 25 | UCI/OpenML/ASU | 32×56 – 3279×1558 | 2–19 | 数值/类别/混合 | 否 |
| GBCFS | 15 | UCI | 101×16 – 165,632×18 | 4–18 | 数值/类别 | 否 |
| FGFSD | 20 | UCI/ASU/GEM | 高维小样本 + 低维大样本 | 2–15 | 数值/混合 | 否 |
| Ze-MGM | 16+4 | UCI/公开 + KEEL | 50×4435 – 12,960×19 | 2–9 | 数值/类别 | 否 |

一个直接观察：五篇粒球论文的数据集规模上限（约 16.5 万条、2 万维）与工业流量数据（X-IIoTID 82 万条；Edge-IIoTset 的记录数随 ML/DNN 版本与预处理不同，量级更大）不在同一量级；它们的效率结论不能直接外推到工业 NID。

### 3.2 实验类型矩阵

| 论文 | 分类性能 | 消融/变体 | 参数敏感性 | 效率/复杂度 | 统计检验 | 噪声/缺失鲁棒性 | 同预算比较 | 会话级划分 |
|---|---|---|---|---|---|---|---|---|
| CMIM | ✓ | — | — | ✓ | — | ✓（噪声） | — | — |
| FSNID | ✓ | ✓（LSTM 变体） | — | ✓ | —（95% CI） | — | — | — |
| SFS-GBC | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — |
| GBDH-FS | ✓ | ✓（IR/RP 收敛） | ✓ | ✓ | ✓ | — | — | — |
| GBCFS | ✓ | ✓（两种粒球模型） | — | ✓ | — | — | — | — |
| FGFSD | ✓ | — | ✓ | ✓ | ✓ | ✓（标签噪声/模糊） | — | — |
| Ze-MGM | ✓ | ✓（S2-Label 对比） | ✓ | ✓ | ✓ | ✓（缺失标签） | — | — |

"同预算比较"与"会话级划分"两列全为空，是现有文献最明显的两个空白。

### 3.3 指标矩阵

| 论文 | ACC | F1 | Precision | Recall | FPR | 特征数 | 运行时间 | 统计检验 | 其他 |
|---|---|---|---|---|---|---|---|---|---|
| CMIM | ✓（错误率） | — | — | — | — | ✓（固定 50） | ✓ | — | 平衡错误率 |
| FSNID | ✓ | ✓ | — | — | ✓ | ✓（保留比例） | ✓ | — | top-3 特征间 MI |
| SFS-GBC | ✓ | — | — | — | — | ✓ | ✓（复杂度） | ✓ | SD、CD 图 |
| GBDH-FS | ✓ | — | — | — | — | ✓ | ✓ | ✓ | 收敛曲线、平均排名 |
| GBCFS | ✓ | ✓ | — | — | — | — | ✓ | — | 异常检测准确率、t-SNE |
| FGFSD | ✓（ma） | ✓ | ✓（mp） | — | — | ✓（fn） | ✓（复杂度） | ✓ | FSR、CER |
| Ze-MGM | ✓ | — | — | — | — | ✓ | ✓ | ✓ | 平均排名、t-SNE |

注意：这里的 F1 多为二分类或加权 F1，没有一篇报告 Macro-F1；也没有一篇报告"训练期样本最少的三个攻击类的平均召回率"。课题一把这两项作为主指标，是与现有实验最直接的差异。

### 3.4 三条空白

1. **交集空白，而非"从未有人做".** 粒球计算已进入工业 IIoT 检测（GBIFS, IEEE TFS 2026），NID 社区也已在 X-IIoTID/Edge-IIoTset 上做特征选择（如 MI+XGBoost、LightGBM+SSA 等）。真正的空白是三条线的交集：粒球特征选择 × 工业 IIoT 流量 × 固定字段预算与局部条件增益。这个交集在本文九篇中没有出现，在可检索的粒球特征选择文献中也很薄；但不能表述为"所有方法都没有使用工业 IIoT 数据"。
2. **约束空白.** 五篇粒球论文的停止条件分别是：阈值 \(\lambda\)（SFS-GBC）、超边剪枝到空集（GBDH-FS）、约简/最小新增（GBCFS）、约简/熵下降（FGFSD）、约简条件（Ze-MGM）。没有一篇把 \(|S|=B\) 写成硬约束，因此也没有"同预算"对照。
3. **评价空白.** 现有工作回答的是"这个球/这个子集有多好"（局部量只依赖 \((S,b)\)），没有回答"在球内加入候选字段 \(X\) 还能降低多少类别不确定性"（局部量依赖 \((S,b,X)\)）。这正是形式化文档中 \(\phi_S(b)\) 与 \(\phi_{LCG}(S,b,X)\) 的区别，也是课题一在实验上必须单独检验的机制。

### 3.5 同领域可对比方法：固定 \(k\) 有，同预算比较少

判断"相同问题"的三个条件：

1. 数据是工业 IIoT 流量（X-IIoTID、Edge-IIoTset 或同类）；
2. 约束是固定字段预算 \(B\)。这里要拆成两半：**2a** 选出固定 \(k\) 个字段；**2b** 在同一 \(k\) 下比较多个方法；
3. 准则是局部条件增益/条件熵，并做冗余校正。第 3 条是本项目的预期实现，不作为筛选对照的硬条件。

按 1+2a 检索：**有**。按 1+2a+2b 检索：**在 X-IIoTID/Edge-IIoTset 上没有找到**。

| 工作 | 数据 | 特征选择方法 | 固定 \(k\) | 同预算比较 | 指标 | 链接 |
|---|---|---|---|---|---|---|
| Bilaskar et al., 2024（Chi-square + PART） | Edge-IIoTset | 卡方 | 是（top-20） | 未明确 | ACC、建模时间 | [链接](https://tarupublications.com/journals/jsms/volume/27/issue/5/an-intrusion-detection-system-for-industrial-iot-using-chi-square-feature-selection) |
| Abou Elasaad et al., 2025（AegisGuard） | X-IIoTID、CIC-IoT2023、IoT-Intrusion、RT-IOT2022 | QIFSA（F-test + MI + RF importance） | 否（平均约 12.5，数据驱动） | 否 | ACC、F1、FPR、AUC、特征缩减率 | [DOI](https://doi.org/10.3390/s25226958) |
| IJRASET, 2025（轻量 ML 对比） | Edge-IIoTset、ToN-IoT、WUSTL-IIoT 2021 | 卡方 + SMOTE | 未明确 | 否 | ACC | [链接](https://www.ijraset.com/research-paper/intrusion-detection-in-iot-and-iiot-comparing-lightweight-machine-learning-techniques) |
| Chen et al., 2024（LightGBM + 改进 SSA） | 大规模 IoT（数据集需核对） | 改进 SSA wrapper | 否（算法定） | 否 | ACC、F1 | [链接](https://www.nature.com/articles/s41598-024-69968-2) |
| Li et al., 2024（FS vs FE） | TON-IoT | 相关性 FS vs PCA | 是（9/22/33/47/77） | **是**（同一特征数） | ACC、F1、MCC、时间 | [链接](https://link.springer.com/article/10.1186/s40537-024-00892-y) |
| Morán-Fernández et al., 2025（CMIM/IAMB 低精度） | UCI/DNA/HARS（非工业 IIoT） | CMIM、IAMB | top-n 5/10/20 | 否 | TPR、ACC、Friedman | [链接](https://www.sciencedirect.com/science/article/pii/S0031320325000354) |

读表要点：

- **固定 \(k\) 有**：Chi-square + PART 在 Edge-IIoTset 上固定选 top-20；AegisGuard 在 X-IIoTID 上做特征选择，但选出的数量是数据驱动（平均约 12.5），不是固定 \(B\)。
- **同预算比较少**：域内论文通常只报"用 top-\(k\) 达到多少 ACC"，不比较多个方法在同一 \(k\) 下的表现。表里唯一明确做同预算比较的是 Li et al. 的 FS vs FE，但它在 TON-IoT 上，不在 X-IIoTID/Edge-IIoTset。
- **CMIM 在 IoT 上的版本**：Morán-Fernández et al. 把 CMIM/IAMB 做到低精度、面向边缘设备，但实验数据是 UCI/DNA/HARS，不是工业 IIoT；它是方法族参考，不是域内 baseline。

对本项目的直接含义：

- 域内 baseline 可以用 **Chi-square top-\(B\)**（最容易复现）和 **AegisGuard 的 QIFSA**（需确认代码可得性；否则按其三项评分复现）。
- 同预算比较的协议可以参考 Li et al.（固定 9/22/33/47/77，所有方法同一特征数），但数据和结论必须换成 X-IIoTID/Edge-IIoTset 重跑。
- "工业 IIoT + 固定 \(B\) + 同预算比较"三者同时满足的工作，目前仍未找到；这比"完全没人做工业 IIoT 特征选择"更精确，也更能说明本项目的实验设计缺口。

---

## 4. 对课题一实验设计的启示

### 4.1 数据集与划分

- **主数据集 X-IIoTID、复验数据集 Edge-IIoTset** 的选择是合理的：前者多源、类别不均衡、含三级标签；后者协议与设备覆盖更广，可检验跨分布稳定性。
- **必须自建会话级划分**：现有五篇粒球论文使用随机 k-fold（SFS-GBC、GBDH-FS、FGFSD、Ze-MGM）或按类别比例模拟的数据流（GBCFS），FSNID 使用原始划分或 80:20；都没有"同一会话不跨集合"的约束。课题一应在数据卡中记录会话 ID、按会话/时间划分，并报告跨集合会话数（应为 0）。
- **建议保留一个通用表格数据集做机制对照**（如 Wine 或 Heart2），便于与 SFS-GBC/GBDH-FS 的公开结果对话；但主结论必须来自工业数据。

### 4.2 预算与对照

- 主预算建议按课题 PDF：若 FSNID 可沿用原评分定义处理多分类，用其在当次训练数据上选出的字段数作为主预算；否则以 \(B=5\) 为主预算，FSNID 只用于二分类复现。
- 对照至少包含：全局 MI、CMIM、SFS-GBC；可复现的 FSNID 作为二分类对照；另加"随机等规模字段集"作为下限。
- 必须报告**预算-性能曲线**（B 从 1 到 20 或到全特征），而不是只报一个预算点；这是现有文献没有做的。

### 4.3 指标

- 主指标：Macro-F1。
- 辅指标：各类召回率；训练期样本最少的三个攻击类的平均召回率；正常/攻击合并后的攻击召回率与正常误报率；选中字段数；训练与推理时间。
- 统计：十次配对重复，报告 mean±SD 或 95% CI；主比较用 Friedman + Nemenyi，pairwise 用 Wilcoxon（与 GBDH-FS/Ze-MGM 的惯例一致）。
- 不建议只报 ACC：X-IIoTID 的正常/攻击比例接近 1:1，但子类极不均衡，ACC 会被多数子类主导。

### 4.4 建议的实验矩阵

| 实验 | 目的 | 数据 | 对照 | 指标 |
|---|---|---|---|---|
| E1 主比较 | 同预算下是否更优 | X-IIoTID 主、Edge-IIoTset 复验 | MI、CMIM、SFS-GBC、随机 | Macro-F1、少数类召回、FPR |
| E2 预算曲线 | 预算敏感性 | 同上 | 同上 | Macro-F1 vs B |
| E3 消融 | 纯度引导、最小剩余增益各自贡献 | X-IIoTID | 去掉纯度指导、同组数 K-means、取消冗余校正 | Macro-F1、字段数 |
| E4 机制检验 | 能否找回"全局弱、局部强"的字段 | 合成数据（条件交互、重复、噪声字段） | 全局 MI、CMIM | 找回率、Macro-F1 |
| E5 稳定性 | 划分/种子敏感性 | X-IIoTID | 10 次配对重复 | mean±SD、CD 图 |
| E6 效率 | 建球成本 | X-IIoTID | SFS-GBC、GBDH-FS | 运行时间、复杂度 |

### 4.5 需要提前核对的细节

1. **FSNID 复现**：核查研究生复现时使用的数据版本、原始子类与划分索引；若索引不可追溯，不要声称"复现"，只声称"同预算对照"。
2. **Edge-IIoTset 的 61 维**：这是作者从 1,176 个候选特征中筛选后的特征集，不是原始采集字段；课题一若用它做"字段预算"，需说明预算的单位是"筛选后特征"还是"原始可采集字段"。
3. **X-IIoTID 的标签层级**：三级标签对应不同分类粒度；主实验应明确用哪一级（建议子类级），并在数据卡中固定，避免用测试成绩反选层级。
4. **类别缺失**：若验证/测试出现训练期未见的类别，闭集方案会报错；需在划分阶段检查并记录，不能自动删类。
5. **会话泄漏**：X-IIoTID 含多源记录，同一攻击活动可能产生多条记录；仅靠"相同特征向量"不足以判定同一会话，需使用数据提供方的会话/时间标识。

---

## 5. 一句话总结

九篇文献分别回答了"如何快速选特征"（CMIM）、"如何在全特征集上剔除无信息特征"（FSNID）、"如何用粒球几何评价子集"（SFS-GBC）、"如何用超图处理高阶相关"（GBDH-FS）、"如何在开放环境持续选择"（GBCFS）、"如何处理模糊样本"（FGFSD）、"如何建模弱监督不确定性"（Ze-MGM），以及"工业 IIoT 数据长什么样"（X-IIoTID、Edge-IIoTset）。它们共同留下的问题是：**在固定字段预算下，给定全部已选字段形成的局部样本群，候选字段还能提供多少新增信息**——这正是课题一 GB-LCG 要回答的问题，也是其评测设计需要补上的空白。

---

## 6. 核验说明

- 五篇粒球论文的数据集名称、规模、实验设置与指标，取自 PDF 原文的 Table I/II/III 与 Experiments 章节；其中 SFS-GBC 的 20 个数据集见 Table I（p.2564），GBDH-FS 的 25 个数据集见 Table V（p.6342），GBCFS 的 15 个数据集见 Table II（p.8975），FGFSD 的 20 个数据集见 Table II 与 Fig. 4，Ze-MGM 的 16 个数据集见 Table I（p.4592）、4 个长尾数据集见 Table VII（p.4599）。
- FSNID 的数据集、指标与实验设计，取自 arXiv:2411.11603v1 的 Experiments 章节；正文以图为主，精确数值在附录 G–K。
- X-IIoTID 的 820,834 条、68 特征、三级标签，取自作者 GitHub 数据说明；Edge-IIoTset 的 61 特征、14 类攻击、7 层试验床，取自 IEEE DataPort 数据说明与 IEEE Access 论文摘要。
- 关于"工业 IIoT 数据是否进入粒球特征选择"：本文的"没有"仅指九篇参考文献的范围。扩大检索可见 GBIFS（IEEE TFS 2026）已将粒球与直觉模糊集用于工业 IIoT 入侵检测，NID 社区也有多篇在 X-IIoTID/Edge-IIoTset 上做特征选择的工作；因此第 3.4 节把空白限定为"粒球特征选择 × 工业 IIoT × 固定预算"的交集，而不是"所有方法都未使用工业 IIoT 数据"。
- 本文只做文献事实梳理与对照，不替代对原论文实验结果的独立复现。
