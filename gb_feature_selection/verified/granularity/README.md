# 粒球停止规则和分组作用复验（2026-12-14）

本轮为探索性研究。保留 gain 作为旧基线，新增 bic。当前没有依据宣称监督粒球稳定优于 K-means。

## 为什么改

旧 gain 只比较最纯子球和父球的多数类比例。若两个子球各有 100 条，类别计数分别为 (60,40,0) 和 (60,0,40)，父子纯度均为 60%，但分裂可以消除 80 bit 的总类别不确定性。新规则使用全部类别和两侧样本量。

令 n 为父节点样本数，C 为父节点实际出现的类别数，H 以 bit 计。对原几何二分，计算

    D = n H(Y) - nL H(Y|L) - nR H(Y|R) - (C-1) log2(n) / 2

仅 D > 0 时继续分裂。惩罚项借用 BIC 比较两套与一套多项分布的参数差。局部类别稀疏、递归划分、同批标签参与分裂和打分都会限制该近似，这里不作显著性解释。bic 不使用 purity_limit，仍遵守最小叶样本数与深度限制。候选打分仍用球内二分和最小剩余增益。

## 核对旧结果

使用旧实验的训练行哈希、字段索引、64 树及十个种子，仅复核此前已经使用的合成测试集。旧列序下两种方法逐次 Macro-F1 最大复现误差为 0。

|合成测试集列序|gain|K-means|差值（百分点）|
|---|---:|---:|---:|
|入选顺序|0.868914|0.871140|−0.223|
|原始列顺序|0.866941|0.866780|+0.016|

两种方法使用各自入选的集合，排序只影响森林输入。当前实验通过 model_order=original 固定模型列序，fields.csv 仍记录入选轨迹。旧配置默认 rank。

## 机制与反例

每轮 4096 行，20 个独立生成种子，独立二值 a、b、c，另加 a 的副本及 10 列噪声。60% 的样本恒为多数类，比例 q 的样本以 (a,b) 对应四个类别，其余样本以三位 XOR 对应另外两类。表中每格为给定 a,b 后选中 c 的次数 / 从零选择三个字段时包含 c 的次数。后者可能偶然命中，尤其 q=0 时。

|q|gain|bic|纯几何|与 bic 匹配组数的 K-means|
|---|---:|---:|---:|---:|
|0|2/7|2/7|20/5|2/7|
|0.05|1/1|20/20|20/20|20/20|
|0.25|3/3|20/20|20/20|20/20|

q=0 时，监督分裂没有可观察的类别分布变化，两个规则均停在根节点。此时 K-means 也受单组限制。即使几何方法在给定锚点时能找回 c，贪心起步仍可能失败。原有 OR/XOR 机制样本换用 bic 后 10/10 找回，不能据此推断真实性能。

## 验证设计

两套数据均使用 10 个配对种子，每次分层抽取训练池的 80%，同一验证集、同一字段原序、相同 64 棵平衡随机森林和 k=5。all 为全字段参照。joint 采用至多十箱的离散联合条件互信息。所有比较均为探索性描述，种子不是独立数据集。

- 自由选择时，K-means 由自身当前字段对应的监督树决定组数，选择路径可能分叉。
- fixed 系列只检验第五个字段。固定同一批训练样本及 CMIM 所选前四列，按各自规则建树，K-means 严格匹配非空组数，随机对照打乱组标签并保留组大小。随机分组只用于训练选列。不同停止规则之间组数仍可能不同。
- X-IIoTID 按 class1 每类至多 1200 条，抽取 19619 条、15851 个原始字段向量组。先解析四列布尔值，再按 16 个原始候选字段指纹分组，按类别目标分配约 60/20/20。三个集合均含 19 类。分组无法保证会话隔离，预处理后验证集有 0.204% 的向量与训练重合。训练最少三类为 Fake_notification、MitM、crypto-ransomware，其中验证样本分别为 6、24、92。未对这份数据的测试集预测或评分。

## 验证集 Macro-F1

|方法|合成数据|X-IIoTID 19 类|
|---|---:|---:|
|全字段参照|0.88942|0.86010|
|全局 MI|0.73228|0.82722|
|CMIM|0.87905|0.82763|
|联合离散 CMI|0.83062|0.86129|
|纯几何|0.87754|0.83408|
|gain|0.88186|0.82447|
|与 gain 对应的 K-means|0.87324|0.83031|
|bic|0.87595|0.82181|
|与 bic 对应的 K-means|0.87312|0.81784|
|后续探索，gain 加分位数候选编码|0.87321|0.84743|

真实样本中 bic 对 gain 为 1 胜 4 平 5 负，对联合离散 CMI 为 0 胜 10 负。固定 CMIM 前四个字段 Duration、Des_ip_bytes、Scr_ip_bytes、byte_rate 后，六种分组在十个种子中均选择 is_syn_only，Macro-F1 均为 0.84688。这项对照没有分辨几何结构优劣的能力。合成数据中固定前四列时，gain 为 0.87577，对应 K-means 为 0.86823，随机分组为 0.87905。

## 候选分箱追查

看到以上验证结果后才追加的探索，存在选择偏差。保持 gain、局部二值冗余控制和原始列序，将候选字段的球内中位数二分换成全训练子样本拟合的至多十箱编码。低基数字段保留不同取值，其他字段按分位点分箱。每个球仍单独计算条件信息。local_counts.csv 在 quantile 模式下以 side 表示从零开始的箱号，threshold 表示该箱右端点，末箱为正无穷。

真实数据第二步在相同 Duration 锚点下，二分十次均选择 is_syn_only，分位数十次均选择 Des_ip_bytes。真实数据均值比旧版高约 2.30 个百分点，合成数据低约 0.86 个百分点。分箱同时改变边界位置和箱数，多箱可能放大稀疏计数偏差，且候选与冗余控制的分辨率不一致，复制字段不再保证得分为零。结果支持继续检验离散化策略，尚不能把提升归因于粒球。下一步可用同一套候选箱与冗余控制箱检验复制字段、按不同前缀和预算重复，预先锁定规则后再做独立外部验证。

正式 fit 入口与独立候选探查脚本在两个数据集各 10 个种子上逐次核对，字段顺序和 Macro-F1 均一致。分位数版本对旧 gain 在真实验证集为 10 胜，合成验证集为 1 胜 3 平 6 负。真实验证集的最少三类平均召回从 64.01% 升至 71.68%，正常误报率从 26.42% 降至 21.58%，合并攻击召回率从 98.32% 降至 97.99%。这些指标均来自同一个划分。

## 复现

在 gb_feature_selection 目录使用项目虚拟环境。输出位置需为空或不存在，以下命令采用新的目录。历史重放依赖本地旧 run_meta.json 和 result.csv。

```powershell
python -m scripts.xiiotid_pilot '../datasets/X-IIoTID dataset.csv' data/pilot19_repeat
python -m scripts.granularity_study data/pilot19_repeat/bundle runs/pilot_repeat
python -m scripts.granularity_study data/demo runs/demo_repeat
python -m scripts.candidate_probe data/demo runs/demo_repeat/candidate.csv
python -m scripts.candidate_probe data/pilot19_repeat/bundle runs/pilot_repeat/candidate.csv
python -m gbfs fit --data data/pilot19_repeat/bundle --config configs/quantile_pilot.json --out runs/quantile_repeat
python -m scripts.replay_demo_order runs/purity_ablation_10seed/gain runs/demo_repeat/order.csv
python -m scripts.minority_probe runs/minority_repeat
python -m gbfs mechanism --seeds 10 --purity-mode bic --out runs/mechanism_repeat
python -m unittest discover -s tests
```

标准训练入口可使用 configs/bic_pilot.json。该配置只运行 bic 及常规对照，完整的固定前缀实验使用上面的 granularity_study。
