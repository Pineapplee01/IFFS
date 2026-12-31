# IFFS · 基于粒球的工业流量特征选择

[快速开始](gb_feature_selection/START_HERE.md) · [字段频次](gb_feature_selection/verified/03_gb_local/results/selection_frequency.csv) · [45 种方法](materials/tables/ranking_rf5.csv) · [八阶段实验](gb_feature_selection/verified/README.md) · [复现核验](gb_feature_selection/docs/Verification.md)

**如果工业流量检测器只能用五个字段，哪些字段值得保留？** 本分支研究一个更具体的问题。在连接时长、包长等已有字段相近的流量中，某个全局区分能力较弱的字段，能否帮助分开原先容易混淆的攻击？

`gb-fs-cmz` 用粒球估计局部增益，先提出候选，再在训练数据内比较检测效果。该流程暂用 **GB-LGR**（Granular-Ball Local Gain with Re-evaluation）作为说明名称。代码、命令和历史表格沿用 `GB_local`，便于核对历次实验。该名称不代表已经确立算法首创性。

## 主要结果

**五个工业与物联网来源上，五字段 RF80 的外折 Macro-F1 为 66.289%，在归档的 45 种方法中按均值排第 4。** 与相同复核流程的 CMIM 相比，五个来源中四个提高，均值增加 0.558 个百分点。与按大小分区相比，均值低 0.106 个百分点。当前没有稳定领先普通局部分区的证据。

| 方法 | Macro-F1 ↑ | 正常误报率 ↓ | 攻击宏召回 ↑ | 与 GB_local 选出相同集合的折数 |
|---|---:|---:|---:|---:|
| GBNRS-Omega（预算适配） | 66.551 | 22.842 | 67.881 | 0 / 75 |
| Blind_local | 66.395 | 24.700 | 68.108 | 52 / 75 |
| KM_local | 66.377 | 25.144 | 68.410 | 33 / 75 |
| **GB_local** | **66.289** | **24.690** | **68.279** | — |
| CMIM6_split | 65.731 | 25.184 | 67.856 | 14 / 75 |
| MI | 63.760 | 28.127 | 67.485 | 0 / 75 |

前三项为百分数，来源等权。每个来源五次重复、每次三折，每折训练 12,000 行、外测 6,000 行。相同集合忽略入选顺序。各方法计算成本不同，GBNRS-Omega 是本项目的固定预算适配实现。排名只描述这套协议。

![五个工业与物联网来源在二至五字段下的 RF80 预算曲线](materials/figures/budget_curve.svg)

[各预算与模型的精确值](materials/tables/budgets.csv) · [逐来源差值](materials/tables/by_source.csv) · [四模型与七源汇总](materials/Analysis.md)

## 1. 研究贡献

- **候选评价。** 固定已有字段形成的分区，在相同流量群内比较候选带来的类别不确定性下降。
- **训练内复核。** 分别估计两个半组的局部增益，合并提名后用两种分类器双向复核。导出每轮的得分、入围名单和四次验证成绩。
- **分区对照。** 匹配候选数、复核器和同一前缀下的区域数，检查纯度停止是否改变提名、最终选择与检测性能。
- **组合验证。** 在七个来源追踪选列路径，从固定背景的局部识别到自主选列，再到五列终点的一换一交换。保留成功案例和反例。

## 2. 方法

![GB_local 的首列选择、两半估分、候选复核与外折评价](materials/figures/algorithm_flow.svg)

首列按全训练折互信息选择。之后在两个训练半组分别用已选列 $S$ 建球。令 $B_h(S)$ 为半组 $h$ 的球编号，$Z_{a,h}$ 为候选字段 $a$ 的训练离散编码。

$$
G(a\mid S)=\frac12\sum_{h=1}^{2}\sum_b
\frac{n_{h,b}}{n_h}I_h(Z_{a,h};Y\mid B_h(S)=b).
$$

每轮保留全局 MI 最高的剩余列，另取五个局部得分最高的候选。四项验证 Macro-F1 均值最高者进入下一步。检测器只使用选中的原数值列经过训练折拟合的数值变换。

[伪代码和决策规则](gb_feature_selection/docs/ALGORITHM.md) · [数学定义](materials/Formalization.md) · [实现](gb_feature_selection/gbfs/selector.py)

### 与团队另一研究分支的关系

| 维度 | [GB-LCG 的核心选择器](https://github.com/Pineapplee01/IFFS/blob/4622d277968e6b5dc8a6c72d3a07d86304badb3e/gb_feature_selection/gbfs/selector.py) | 本分支 GB_local |
|---|---|---|
| 初始字段 | 全局 MI，最多十箱 | 全局 MI，最多五箱 |
| 候选评分 | 局部条件增益，可做逐列最小剩余增益校正 | 两个训练半组的容量加权局部增益均值 |
| 决策 | 按信息分数贪心选列 | 全局保留一列，局部提名五列，分类器复核 |
| 关注点 | 信息量、候选编码和分裂准则 | 入围机会、复核质量和最终组合 |

[TrustLab 复验](gb_feature_selection/verified/07_trustlab/METHODS.md)指原课题材料版本。队友分支后续有其他变体，不同标签和评测协议下的成绩不能直接排名。

## 3. 从一条真实路径看选择过程

TON_IoT 第 0 轮第 0 折，前四列为 `src_mean_size`、`dst_ip_bytes`、`packet_rate` 和 `src_ip_byte_share`。第五步的 `src_packet_share` 初筛只排在剩余列中的第六位，恰好入围。它在六个候选中的复核均分最高，最终五列的外折 Macro-F1 为 90.740%。按大小分区也选中了这五列。

进一步穷举 55 个一换一方案，训练复核选择用 `dst_bytes` 替换最后一列，复核均值由 55.752% 升至 58.502%，外折反而降至 90.309%。这说明训练内选优后仍需检查外折收益。

[候选分数](gb_feature_selection/verified/reproduction/industrial/candidate_scores.csv) · [复核过程](gb_feature_selection/verified/reproduction/industrial/validation_scores.csv) · [交换记录](gb_feature_selection/verified/reproduction/exchange/exchange.csv) · [全部五列顺序](gb_feature_selection/verified/03_gb_local/results/orders5.csv)

![各个来源最常入选五列组合的字段及频次](materials/figures/feature_heatmap.svg)

## 4. 实验与证据

![同样复核预算下的对照方法差值与字段集合重合情况](materials/figures/ablation.svg)

[跨来源图](materials/figures/dataset_comparison.svg) · [八阶段演进图](materials/figures/research_progress.svg) · [同一局部区域的正反案例](gb_feature_selection/verified/07_trustlab/CASES.md) · [五列搜索诊断](gb_feature_selection/verified/08_subset_search/REPORT.md)

原始候选向量分组不能保证会话、设备和时间隔离。重复实验可能共享原始记录，额外同源留出多次使用且部分来源缺类。五列约束指模型输入维度，采集器实际需要的计量项可能更多。[实验设计](materials/Experimental_Design.md) · [审计与限制](materials/Limitations.md)

## 5. 快速开始

从仓库根目录运行。第一项仅依赖 Python 标准库。训练示例使用 Python 3.10，推荐独立虚拟环境。

```bash
python utils/verify_results.py
cd gb_feature_selection
python -m pip install -r requirements-tested.txt
python -m gbfs demo
python -m unittest discover -s tests -v
```

运行产物放在 `outputs/` 下的独立目录。先看 `report.html`，再核对字段顺序和复核 CSV。[不安装也能查看示例](gb_feature_selection/verified/reproduction/README.md) · [准备七源数据](gb_feature_selection/docs/DATA.md) · [重跑四模型与固定组合 RF](gb_feature_selection/docs/REPRODUCIBILITY.md)

## 6. 目录

| 入口 | 内容 |
|---|---|
| [gb_feature_selection](gb_feature_selection/README.md) | 核心算法、基线、配置、脚本、测试和命令行 |
| [verified](gb_feature_selection/verified/README.md) | 历史档案与本次独立复现，分开标注 |
| [materials](materials/Research_Progress.md) | 背景、理论、图表、结果与研究进展 |
| [datasets](datasets/README.md) | 17 个原文件指纹、234 个字段及类别支持量 |
| [utils](utils/) | 归档核查、复现汇总和图表生成 |
| [references](references/README.md) | 资料和权利说明，主线的 [refs_code](refs_code/) 与 [refs_text](refs_text/) 保持原样 |
