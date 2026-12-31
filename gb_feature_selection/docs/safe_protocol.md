# 全量分组评测复现说明

参考 Rehman 等人的 [论文](https://doi.org/10.1109/JIOT.2026.3754627)、[配置](https://github.com/AbdulRehman88/leakage-safe-iot-ids-attention-mi/blob/HEAD/IDS_revision_phase1/IDS_revision_phase1/configs/config.example.yaml) 和 [复现说明](https://github.com/AbdulRehman88/leakage-safe-iot-ids-attention-mi/blob/HEAD/REPRODUCIBILITY.md)。本轮只研究已知类多分类，使用全量原始表，方法和比例有调整，不能拿原文分数直接排名。

## 运行

在 a100 的 ~/panyunze/projects/IFFS 运行以下命令。

```bash
bash gb_feature_selection/scripts/run_a100.sh --safe
```

需要 g++、gb-demo 环境和 XGBoost。此次 xgboost-cpu==3.0.4 安装到 gb_feature_selection/runs/safe_deps_v1，入口自动加入 PYTHONPATH。保留 runs/full3 下的原始代理分组、标签向量和数据卡。每次新建结果目录。IFFS_RANK_JOBS 和 IFFS_JOBS 分别控制排名和评测的并发数，默认 12 和 36。仅生成划分时使用 --safe-register。无参数入口仍为此前的 published 协议。数据和模型输入缓存只保留在服务器。

本轮先执行 --safe-register，然后在同一 IFFS_OUT 环境变量下依次执行 python -m scripts.safe_rank、python -m scripts.safe_eval --lock、python -m scripts.safe_eval --test、python -m scripts.safe_controls、python -m scripts.safe_collisions 和 python -m scripts.safe_report。补充对照与主测试可并行，均未根据测试成绩调整模型。--safe 串行执行相同阶段。编译后设置 IFFS_OUT 为本轮目录，再执行 python -m unittest discover -s tests 可包含 C++ 对照检查。

## 样本与划分

- X 用 class1，排除三个标签和 Date、Timestamp、Scr_IP、Des_IP。其余 61 列包括主机状态及现有告警信息。Edge 用 Attack_type，隔离两列标签，按 Ferrag 原文排除 15 列后保留 46 列。前者不支持仅靠网络流量即可部署的结论。
- 原作者使用预制的 X 423647 行、Edge 88951 行，再去除完整重复行。本项目保留 820834 和 157800 条记录。完全相同的输入以组隔离，按原出现频次计权。Edge 仍有时间格式异常，未据标签人工修复。
- 取旧组、候选原串向量哈希、确定性类型解析后完整向量哈希的等价关系并集，按连通分量划分。旧 X 组基于填补前 16 列数值向量，旧 Edge 组基于双向端点和端口。哈希不含标签。类别临时字典只标识相等关系，正式映射在训练折重新建立。
- 种子 42、123、2024、3407、7777。每种子按整组随机分配 96 次，选择全类覆盖且每类占比与总规模相对偏差平方最小的可行方案，规模项权重 4。没有可行方案时增至 2048 次。选择划分不读取模型表现。每套划分在生成时检查每个原始组、两种指纹和合并组都只落入一个分区。
- cv3 为外层分组三折，开发区内约 85/15 分组拆分。训练区拟合、验证区确定配置后，合并两者重新拟合编码、排名和模型。holdout 为额外约 70/10/20 划分，模型只在训练区拟合，验证区不参与重训。两种协议使用相同数据，不能视为两个独立外部验证集。逐折实际人数见 splits.csv。每个数据集的 seed_fold.npy 按源行号以 0、1、2 对应训练、验证、测试，fold=0 表示 holdout。
- 对完整转换后输入补查训练与留出向量重合率。该检查不要求 5 列投影唯一，也不能保证设备或日期独立。

## 特征与模型

各折只在拟合区学习中位数、众数、类别词表和数值极值，常量及全缺失列自动退出。类别列按作者字段类型与 Edge46 的交集定义。类别训练值按词序编号并缩放，未知类别给负值，数值列训练 MinMax。类别编号存在伪顺序风险。布尔转换为 0/1，非数值及无穷数值按缺失处理。按原始字段计预算。训练生成的参数在服务器 *_ranks.json。

1. M1 在已选字段中递归二均值划分，V5 使用纯度增益 0.07 停止条件，geometry 只用几何和规模限制。最小叶 32，最大深度 10，迭代上限 15。
2. M2 数值采用最多十箱的训练分位数，全部坍缩且有多个取值时单独保留最小值。名义类别采用离散码。MI 为经验频数的全局排名，CMIM 使用逐个已选字段的最小条件信息。另在 holdout 运行数值三近邻、类别离散计数的 sklearn 互信息。缩放后的类别为浮点值，sklearn 会提示其为连续值，已明确传入类别掩码，按不同取值统计。
3. M3 以相同编码计算球号和单个已选字段联合条件下的最小增益。所有方法从第一列独立选择，最高分相差不超过 1e-10 时取原始顺序首项。
4. M4 不减置换偏差。分数为零也按预算补齐，详见 traces.csv。

RF 使用 64 棵树及 balanced，扩展预算 2、3、5、8、12 和全部有效字段。XGBoost 使用 32 轮、深度 5、学习率 0.15、hist，MLP 使用 64 个隐藏单元、批量 2048、学习率 0.003，两者均用训练类频率的平衡权重，只比较 5 和全字段。MLP 在 4 与 8 轮中按验证 log loss 选择，全字段固定 8 轮。均为 CPU 分类器，未做作者的完整超参搜索或注意力模型复现。

valid_GB 在每个划分按 RF 验证 Macro-F1 选择 V5 或 geometry，平局选 V5，再将该决定用于各分类器的同一预算结果。它复用已锁定分支的预测，不额外训练，也不是择优报告测试分数。相同字段与相同模型设置复用同一折的结果。补充对照在 holdout 使用 RF 和 3 近邻 MI，分别报告固定 5 和验证选择的 5、10、20、30、50、全部有效字段中的一个。X65 对照仅将 4 个元数据字段加回分箱 MI，使用同一划分。

## 统计口径

每个种子内的三个外折等权平均，再对五个种子计算均值和样本标准差。逐种子配对差按方法减基线，以百分点报告。训练和留出样本跨种子重复，不按独立重复做显著性检验。Jaccard 为各次入选原始字段集合两两相似度均值。少数类按拟合区样本最少的三种攻击确定，FAR 为正常流量误报率。拟合与预测耗时受共享服务器并发影响，只用于排查计算开销。
