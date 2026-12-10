<!-- page 1 -->

# 基于粒球局部条件增益的工业互联网入侵检测特征选择

# 研究动机与挑战

在固定字段预算下，特征选择需要回答一个具体问题：已经保留了连接时长和包数，包间隔还能提供多少新的类别信息？例如，包间隔在全部流量中的分布可能高度重叠，但在时长、包数相近的一组短连接中，它仍可能有助于区分正常轮询与扫描。反过来，另一个全局排名靠前的字段也可能只是在重复已有字段的信息。

全局互信息逐列评价字段；CMIM则依次考察以单个已选字段为条件的互信息。本课题拟利用全部已选字段形成局部样本群，再在这些局部范围内评价候选字段。关键在于分组尺度：球过大，会混合不同通信行为；球过小，类别熵已接近零，也就难以判断新字段是否有用。

# 方法简述

从训练集上与类别互信息最大的字段开始，仅在已选字段构成的空间中建球。以球内样本最多的类别占比表示纯度。对类别混杂、样本量足以支持二分的球，按当前特征空间中的距离划分为两个子球；达到纯度阈值或子球样本不足时停止。训练标签决定哪些球继续分裂，尚未选入的字段不参与本轮建球。

对每个候选字段，在同一组粒球内按字段取值划分样本，计算划分前后类别熵的差，并按各球样本数加权。为识别重复信息，再逐一给定已有字段的球内取值分组，取候选字段剩余增益的最小值作为排序分数。每轮只加入得分最高的字段，再按更新后的字段集合重建粒球，直到达到预算。最终检测器只使用入选字段。

图1纯度引导的粒球划分、局部增益评分与同预算评测

<!-- footer
研究点一／1
-->

<!-- image: page 1, image/png -->

<!-- page 2 -->

# 实验设计简述

数据与预算。正式任务为正常流量与已知攻击类型的多分类。优先核查研究生复现FSNID时使用的数据、原始子类和划分索引；可追溯、类别覆盖充分且无跨集合会话泄漏时，沿用原划分。若不能满足条件，从X-IIoTID、Edge-IIoTset等公开工业数据中确定主数据集与独立复验数据集。二分类用于前期复现。

同预算比较。若FSNID可沿用原评分定义处理多分类，每次用其在当次训练数据上选出的字段数作为主预算，其他方法选择同样数量的字段；若必须修改原算法，则以预设的5个字段为主预算， FSNID仅用于二分类复现。比较全局互信息、CMIM和粒球特征选择方法SFS-GBC；各方法用相同的随机森林评测，另报告固定字段数下的性能曲线。

机制检验。对照版本保留相同的分裂几何规则、候选评分和分类器，取消纯度对分裂顺序或停止的指导，并控制分组规模；另设同组数K-means和不校正冗余两项对照。用含条件交互字段、重复字段和噪声字段的合成数据区分“给定已选字段后能否找回互补字段”和“从头贪心选择能否找回”的差别。

指标与解释。以Macro-F1为主，报告各类召回率、训练期样本最少的三个攻击类的平均召回率，以及将预测合并为正常／攻击后的攻击召回率和正常误报率。主比较采用十次配对重复。选取一个全局排名低、局部增益高的字段，在独立验证集上沿用训练时的分球和分组规则，复核各类计数和样本量。

# 参考文献

[1] Fleuret F. Fast Binary Feature Selection with Conditional Mutual Information. Journal of Machine Learning Research, 2004,5:    1531–1555.

[2] Westphal C, Hailes S,  Musolesi M. Feature Selection for Network Intrusion Detection. KDD,2025: 1599–1610.

[3] Xu H, Qian J, Yan S, et  al. Supervised Feature Selection Guided by Granular-Ball Computing: A Two-Stage Geometry-Driven  Framework. IEEE Transactions on Fuzzy Systems,2026, 34(8): 2556–2570.

[4] Al-Hawawreh M, Sitnikova E, Aboutorab N. X-IIoTID: A Connectivity-Agnostic and Device-Agnostic Intrusion Data Set for   Industrial Internet of Things. IEEE Internet of Things Journal, 2022,9(5): 3962–3977.

[5] Ferrag M A, Friha O, Hamouda D, et al. Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning. IEEE Access,2022,10:40281–40306.

<!-- footer
研究点一／2
-->

