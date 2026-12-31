# 从独立工程跑出的样例与对照

[执行命令](../../docs/REPRODUCIBILITY.md) · [按折核对](audit_by_fold.csv) · [本次核查范围](../../docs/Verification.md) · [历史八阶段](../README.md)

下载或克隆仓库后，直接用本地浏览器打开下列 HTML。GitHub 网页可直接读右侧 CSV。报告保存运行参数、版本、输入摘要、结果表和初筛记录，不含原始样本或模型权重。

| 入口 | 研究问题 | 可核查的结果 |
|---|---|---|
| [基础演示](basic/report.html) | 程序能否跑通 | [五种方法的结果](basic/metrics.csv) |
| [合成机制](flow-10/report.html) | 给定正确背景与从空集自主选列有何区别 | [十种子汇总](flow-10/comparison.csv) · [150 条逐次记录](flow-10/mechanism.csv) |
| [TON_IoT 五列](industrial/report.html) | 第五列为什么入选 | [决策路径](industrial/selection_trajectory.csv) · [候选初筛](industrial/candidate_scores.csv) · [复核分数](industrial/validation_scores.csv) |
| [分区与名额消融](ablation/report.html) | 从全训练改到分半、从四席改到六席会怎样 | [9 种方法 × 4 个预算](ablation/metrics.csv) |
| [一换一](exchange/report.html) | 训练分更高的交换能否改善外折 | [55 个可交换组合](exchange/exchange.csv) · [前后成绩](exchange/metrics.csv) |
| [TON_IoT 三折](study-ton/report.html) | 同一轮次跨预算和模型复核 | [336 条结果](study-ton/metrics.csv) · [字段频次](study-ton/feature_frequency.csv) |

## 合成实验如何读

使用原工程的生成逻辑，在当前协议上检验五种方法、每个情景 10 个种子。下表只列 GB_local 的命中次数。XOR2 与 XOR3 中，全局边际信息不能保证找到正确的首字段。Flow 中有一个较强的入口，后续仍有两个字段需要共同出现。

| 情景 | 预算 | 已知正确背景后选中 C | 自主选择时含 C | 自主集齐目标组合 |
|---|---:|---:|---:|---:|
| XOR2 | 2 | 10/10 | 0/10 | 0/10 |
| XOR3 | 3 | 10/10 | 0/10 | 0/10 |
| Flow | 3 | 10/10 | 0/10 | 0/10 |

Flow 给定背景时，KM_local 和 Blind_local 同样 10/10，CMIM6_split 为 2/10，MI 为 0/10。此处复用原生成器，选择器改为 GB_local 系列。历史 TrustLab 的 3/10 属于另一算法与协议，结果分开保留。

## 从真实样例定位一次错误交换

TON_IoT 第 0 轮第 0 折，五列 GB_local 的 RF80 Macro-F1 为 90.740%。原组合训练复核分约为 0.5575，换入 dst_bytes 后升至 0.5850，外折降至 90.309%。实选列集和原 searchstudy 的全邻域训练决策一致。该折仅用于检查实现，文中的五来源均值由 75 折得到。

## 如何重建

按[快速开始](../../START_HERE.md)运行 demo、mechanism、benchmark、ablation 和 swap。三折示例使用 `configs/study.json`、第 0 轮 TON_IoT 重建数据和全部三个测试折。每个示例目录的 `config.json` 是实际参数，`run_meta.json` 记录 CSV 摘要与依赖版本。原样例作为核查对象保留，请在新的输出目录运行实验。
