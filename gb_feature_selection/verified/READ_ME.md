# 实际运行记录

这两个目录是解压后的代码从零运行得到的结果。直接打开 synthetic/report.html 或 xiiotid/report.html；对应 CSV 在各自的 results/。示例不含模型权重、原始 CSV 或逐条封存标签，运行代码后本机会完整生成。源文件逐个 SHA-256 在项目根的 SOURCE_SHA256.txt；测试日志见 tests.log。真实数据接入、分组方法、源归档摘要及逐类数请看 xiiotid/source_recipe.json 和 xiiotid/data_card.json。数据清单会列出预处理后相同向量跨集的比例，不能将按特征指纹切分解释为按会话或时间切分。

下面是快速配置的实测，不用于判定方法优劣。特征选择为两个种子的测试 Macro-F1 平均值，半监督为 10% 预算、种子 7 的测试 Macro-F1：

> **2026-12-11 更正。** 下表中 synthetic 与 xiiotid 的 `gb_purity` 都与 `gb_geometry` 逐位相同。这不是巧合，而是缺陷：`purity_limit=0.93` 是绝对纯度阈值，在 4 类问题上几乎不触发，监督项等于不存在。停止规则已改为"分裂纯度增益 < 1 − purity_limit 才停"，复验见 `purity_ablation/`。下表保留为修正前的记录。

| 数据 | 方法 | Macro-F1 |
|---|---|---:|
| synthetic | all_features | 0.8688 |
| synthetic | cmim | 0.8608 |
| synthetic | gb_equal_m | 0.8797 |
| synthetic | gb_geometry | 0.8699 |
| synthetic | gb_no_redundancy | 0.8668 |
| synthetic | gb_purity | 0.8699 |
| synthetic | global_mi | 0.7795 |
| xiiotid | all_features | 0.6922 |
| xiiotid | cmim | 0.6911 |
| xiiotid | gb_equal_m | 0.6922 |
| xiiotid | gb_geometry | 0.6925 |
| xiiotid | gb_no_redundancy | 0.6922 |
| xiiotid | gb_purity | 0.6925 |
| xiiotid | global_mi | 0.6922 |
