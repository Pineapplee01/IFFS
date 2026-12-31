# 实验档案

[项目首页](../../README.md) · [本次复核记录](../docs/Verification.md) · [来源与摘要值](SOURCES.csv)

每个目录先给出实验问题和主要发现，再链接当期报告、预案或原表。建议先看第 03 阶段的统一结果，再读第 07 阶段的正反案例和第 08 阶段的五列交换。

| 阶段 | 主要问题 |
|---|---|
| [1. 起点与单源验证](01_baseline/README.md) | 只用少量字段时，初版局部增益能否超过全局 MI？ |
| [2. 统一基准与跨来源复核](02_benchmark/README.md) | 换来源、预算和分类器后结论是否改变？ |
| [3. 从训练内复核到 GB_local](03_gb_local/README.md) | 复核对照占了多少收益？ |
| [4. 分区与增益机制](04_mechanism/README.md) | 粒球细分的位置会改变得分和入围吗？ |
| [5. 弱字段与易混攻击](05_complement/README.md) | 全局弱字段能否减少局部易混攻击互错？ |
| [6. 候选名额、选择路径和替换](06_feature_replacement/README.md) | 同一名额下换入不同字段，收益能否延续？ |
| [7. TrustLab 复验和真实案例](07_trustlab/README.md) | 原包校正能否避免冗余并改善最终检测？ |
| [8. 五字段组合的一换一搜索](08_subset_search/README.md) | 贪心选完五列后，训练内复核能否识别值得做的交换？ |

## 本次从原文件重建

[独立复现目录](reproduction/README.md)提供基础演示、Flow 与 XOR、TON_IoT 单折与三折、消融和交换的可浏览结果。七源大批量验证按[逐折核验表](reproduction/audit_by_fold.csv)记录，和当期历史报告分开。

## 如何核查

- `03_gb_local/results/rf5.csv` 和 `orders5.csv` 包含 45 种固定五列方法的 105 折，主键为 dataset、repeat、fold、method。`review.csv` 另含 k 和 model，覆盖七种同复核流程的方法。
- `SOURCES.csv` 记录归档文件名、原工程相对路径、处理方式和两端 SHA-256。`verbatim` 表示字节一致，报告节选和离线页面调整了导航，元数据表去除了机器绝对路径。核查脚本还会重算入选频次，比较逐来源均值。各阶段 README 和新编说明独立于历史清单。
- 第 07、08 阶段可直接打开 [TrustLab 交互页](07_trustlab/index.html) 和 [组合搜索交互页](08_subset_search/index.html)。页面沿用原实验嵌入的统计数据。
- 当期报告保留当时的结论和术语。部分历史方案、程序和附件仅在原工程中，归档内的可执行范围见[快速复现](../START_HERE.md)。
