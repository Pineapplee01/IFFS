# 04　分区与增益机制

[全部实验](../README.md) · [项目首页](../../../README.md)

保持前缀和分区数量不变，对照纯度停止、按大小拆分、K-means 和其他分区。粒球倾向细分混杂区域，但容量加权意味着细分不会自动提高该区域的总权重。先检查字段能否入围，再检查复核能否选中。

## 历史报告

- [粒球分区的实际贡献](partition.md)
- [粒球把分区用在了哪里](granularity.md)
- [为什么粒球细分混杂区域，仍会漏掉互补字段？](mechanism.md)
- [粒球引入 FSNID 条件贡献后，能否更好地选出互补字段？](conditional.md)

## 原实验表

原表沿用当期单位、编号和统计口径。各阶段预算、检测器和样本量不同，跨阶段比较请用[统一后的逐源表](../03_gb_local/results/source.csv)。

- [partition/results/overview.csv](results/partition_overview.csv)
- [granularity/results/overview.csv](results/granularity_overview.csv)
- [mechanism/results/funnel.csv](results/mechanism_funnel.csv)
- [mechanism/results/tilt.csv](results/mechanism_tilt.csv)
- [conditional/results/overview.csv](results/conditional_overview.csv)
