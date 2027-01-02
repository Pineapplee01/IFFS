# 发布字段实验与第一折敏感性

a100 目录为 runs/full3_20261230_230952_1229295。通过 bash gb_feature_selection/scripts/run_a100.sh --diagnostic 运行。全量 Edge 157800 行、X 820834 行。每折预测记录和逐类指标汇总在两个 scores.json 中，不含原始逐行样本或逐行预测。运行 python check.py 核对样本数、候选字段、固定前缀、预算，并生成 sensitivity.csv。delta 按同折方法减 CMIM 计算，omit 为去掉对应折后仅对另外两折差值取平均（百分点），未重新训练，也不作为独立检验。

M1 分别使用监督增益与纯几何二均值，M2 训练折自动解析、缩放与离散编码，M3 逐字段最小条件信息，M4 不做置换校正。fixed_ 固定 CMIM 前四列，equal_m 与 random 匹配监督组，未匹配几何组。X 的前两项高度依赖源地址和日期，Edge 首选 TCP 序列和确认信息。仅作同数据采集环境的对照。此前 semantic_k5 的 36/26 方案只作历史记录。详见 [预处理说明](../../docs/semantic_cv.md)。
