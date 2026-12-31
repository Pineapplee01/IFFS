# 选了什么，收益来自哪里

[字段频次](../gb_feature_selection/verified/03_gb_local/results/selection_frequency.csv) · [五列原始顺序](../gb_feature_selection/verified/03_gb_local/results/orders5.csv) · [逐源成绩](../gb_feature_selection/verified/03_gb_local/results/source.csv)

![按来源核对增益](figures/dataset_comparison.svg)

表中为五列 RF80 外折 Macro-F1（%），最后一列列出 GB_local 在该来源 15 折全部入选的字段。每折使用实际选出的完整五列训练模型。

| 来源 | MI | CMIM6_split | GB_local | KM_local | Blind_local | 15/15 入选 |
|---|---:|---:|---:|---:|---:|---|
| X-IIoTID | 68.061 | 71.068 | 71.858 | 72.304 | 71.501 | Duration |
| TON_IoT | 80.723 | 79.134 | 79.378 | 79.352 | 79.378 | src_mean_size |
| WUSTL | 87.074 | 94.170 | 94.130 | 94.759 | 95.143 | dTtl、sTtl |
| Edge | 19.402 | 18.713 | 19.941 | 19.718 | 19.562 | tcp.len、http.content_length |
| Farm | 63.539 | 65.568 | 66.138 | 65.752 | 66.388 | orig_ip_bytes |
| CIC | 63.672 | 82.485 | 82.288 | 82.552 | 82.150 | Init_Win_bytes_forward |
| UNSW | 51.033 | 55.854 | 54.833 | 54.777 | 54.909 | sbytes、ct_srv_dst、ct_state_ttl |

- **字段依赖来源。** WUSTL 的两项 TTL 很稳定，也可能和采集环境有关。频次反映这一协议下选择是否稳定。把频次最高的五列凑成固定组合，需要重新做独立测试。
- **对照流程影响解释。** 五个工业与物联网来源中，GB_local 相对单列 MI 的平均优势为 2.529 个百分点，TON_IoT 上 MI 更高。同流程 CMIM6_split 缩小了差距。K-means 和按大小分区的均值略高，难以把整体收益归因于纯度停止。
- **局部改善未必延续。** 在原包复验中，早期 19 个当步联合改善事件有 3 个保持到五列，均来自 WUSTL。[逐项案例](../gb_feature_selection/verified/07_trustlab/CASES.md)同时保留改善、反转和误报变化。
- **搜索上限与实际收益要分开。** 对 GB_local 终点，75 个工业与物联网外折中有 32 折存在一种交换，可使两批成绩同时提高至少 1 个百分点。按训练复核实际选中这类交换的只有 6 折。[邻域诊断](../gb_feature_selection/verified/08_subset_search/REPORT.md)


## 不同评价协议的结果

两种口径都采用外折 Macro-F1 百分数。四模型列还对 k=2、3、4、5 和 RF、LR、KNN、XGB 等权。两列口径同时更换了预算和模型，不能把它们的差值归因于某个单一因素。

| 提名方法 | 五源 RF 五列 | 七源 RF 五列 | 五源四模型 2–5 列 | 七源四模型 2–5 列 |
|---|---:|---:|---:|---:|
| MI6_split | 64.384 | 62.918 | 55.749 | 53.168 |
| mRMR6_split | 64.636 | 63.633 | 55.778 | 52.951 |
| JMI6_split | 65.147 | 66.137 | 56.582 | 54.826 |
| CMIM6_split | 65.731 | 66.713 | 56.805 | 55.043 |
| GB_local | 66.289 | 66.938 | 57.225 | 55.063 |
| KM_local | 66.377 | 67.031 | 57.233 | 55.146 |
| Blind_local | 66.395 | 67.005 | 57.322 | 55.126 |

同样的五列约束下，GB_local 与 Blind_local 在 75 折中有 52 折完全同选。其余 23 折才是调查分区差异如何改变终点的直接入口。对比 KM_local 和 CMIM6_split，相同集合分别为 33 折和 14 折。集合重合不要求顺序相同。

[排名、误报和集合重合](tables/ranking_rf5.csv) · [逐源表](tables/by_source.csv) · [预算与模型](tables/budgets.csv) · [复现核验](../gb_feature_selection/docs/Verification.md)
