# 数据来源与候选字段

[234 个候选字段及依赖](fields.csv) · [原始文件名、字节数与 SHA-256](sources.csv) · [逐折类别支持](labels.csv) · [重合与留出审计](../gb_feature_selection/verified/07_trustlab/DATA.md)

候选表只列字段元数据，列号按来源从 0 起。`csv_inputs` 给出原始输入，`basis` 标示直接使用或派生。`labels.csv` 按类别统计训练、外折及同源留出支持数。来源链接沿用原研究记录，获取与使用请遵守各发布方条款。

| 代号 | 来源 | 目标列 | 候选数 | 类别数 | 处理 |
|---|---|---|---:|---:|---|
| profile | [X-IIoTID](https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset) | class2 | 22 | 10 | 流量统计、状态和比例，排除告警和其他标签 |
| ton | [TON_IoT 网络子集](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset) | type | 16 | 10 | 八个计量列加八个派生列 |
| wustl | [WUSTL-IIoT-2021](https://www.cs.wustl.edu/~jain/iiot2/index.html) | Traffic | 38 | 5 | 去除地址、端口、Target、时标和 IdleTime |
| edge | [Edge-IIoTset](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | Attack_type | 24 | 12 | ML 子集，按去标识向量支持筛选类别 |
| farm | [Farm-Flow](https://zenodo.org/records/10964648) | traffic | 35 | 9 | 2022 年 8–10 月，删除端点和二元标签 |
| cic | CIC-IDS2017 | Label | 62 | 15 | MachineLearningCVE 八张 CSV，去端口和指定冗余列 |
| unsw | UNSW-NB15 | attack_cat | 37 | 10 | 合并官方两批数据再分组，排除编号、类别文本输入和 TCP 序列号 |

前五项为工业与物联网组，最后两项为通用网络补充。各来源单独训练。原始文件核对表中的压缩包文件名沿用本地历史命名。历史来源使用 [prepare](../gb_feature_selection/docs/DATA.md) 从这些版本直接清洗、派生和分组。其他来源可使用[自有流量表入口](../gb_feature_selection/START_HERE.md)，提供非负数值候选表和预定义折号。

主协议每来源五轮三折。Edge、Farm、CIC 的同源留出分别覆盖 8、8、12 类。历史的类别资格和部分常量排除使用了来源级信息。会话、采集时间和设备可能交叉。
