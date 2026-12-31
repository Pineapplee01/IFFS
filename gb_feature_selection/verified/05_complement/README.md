# 05　弱字段与易混攻击

[全部实验](../README.md) · [项目首页](../../../README.md)

按训练内定义锁定已有字段、局部区域和攻击对。一个字段能在局部减少互错，也可能把样本误判成其他攻击。结合全折 Macro-F1、正常误报和续选表现判断实际贡献。各报告的弱列阈值和机会分母以当期定义为准。

## 历史报告

- [基于粒球的工业流量特征选择，原始研究假设成立吗？](motivation.md)
- [粒球能否借助易混类别找到更有用的流量字段？](pairfs.md)
- [用粒球内的实际分类错误评价工业流量字段](confusion.md)
- [粒球找到的局部增益，能否换来更好的特征子集？](relative.md)
- [全局弱字段何时值得保留，粒球能否提前发现？](complement.md)
- [最有贡献的训练粒球中，弱字段能否区分原先易混的两类攻击？](REGION.md)

## 原实验表

原表沿用当期单位、编号和统计口径。各阶段预算、检测器和样本量不同，跨阶段比较请用[统一后的逐源表](../03_gb_local/results/source.csv)。

- [motivation/results/review_summary.csv](results/motivation_review_summary.csv)
- [pairfs/results/overview.csv](results/pairfs_overview.csv)
- [confusion/results/overall_groups.csv](results/confusion_overall_groups.csv)
- [relative/results/score_summary.csv](results/relative_score_summary.csv)
- [complement/results/context_main.csv](results/complement_context_main.csv)
- [complement/results/region_coverage.csv](results/complement_region_coverage.csv)
