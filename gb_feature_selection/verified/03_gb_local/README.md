# 03　从训练内复核到 GB_local

[全部实验](../README.md) · [项目首页](../../../README.md)

V4 在四个候选中复核，V5 尝试跨组一致性，V6 比较粒度尺度。后续 jointstudy 将候选扩大到六个，按两半局部增益均值提名。自主路径用于比较最终成绩，固定前缀用于比较当步选择。

## 统一后的核查表

[逐折字段顺序](results/orders5.csv) · [五列 RF](results/rf5.csv) · [六候选方法逐折比较](results/review.csv) · [原来源均值](results/source.csv) · [字段入选频次](results/selection_frequency.csv)

以上表格采用从 0 起的轮次、折号和列号。F1 为百分制。逐折表按来源、轮次、折和方法标识，六候选表另加预算和模型。列号按各来源的候选表排列，fields 用竖线分隔。GB_local 的主结果和字段频次可以通过根目录 utils/verify_results.py 复算。

## 历史报告

- [粒球能否找到真正互补的流量字段](v4.md)
- [跨分组一致性对粒球选列的影响](v5.md)
- [SplitMean 多组粒球融合实验](v6.md)
- [多个已选字段共同划分局部区域，能否选出更好的工业流量特征？](jointstudy.md)
- [自主选列核验](AUTO.md)
- [联合条件研究 · 新评测前锁定](PLAN.md)

## 原实验表

原表沿用当期单位、编号和统计口径。各阶段预算、检测器和样本量不同，跨阶段比较请用[统一后的逐源表](../03_gb_local/results/source.csv)。

- [v4/results/leaderboard.csv](results/v4_leaderboard.csv)
- [v4/results/weak_counts.csv](results/v4_weak_counts.csv)
- [v5/results/leaderboard.csv](results/v5_leaderboard.csv)
- [v6/results/overview.csv](results/v6_overview.csv)
- [jointstudy/results/auto_primary.csv](results/jointstudy_auto_primary.csv)
- [jointstudy/results/auto_paths_summary.csv](results/jointstudy_auto_paths_summary.csv)
- [jointstudy/results/fixed_summary.csv](results/jointstudy_fixed_summary.csv)
