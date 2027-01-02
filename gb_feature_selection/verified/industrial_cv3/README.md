# 工业流量特征选择统一三折交叉验证

## 问题与协议

历史的五折、重复抽样和单次测试无法放在同一张表内直接比较。本轮沿用两个研究子集，每条样本恰好一次留出，共用 [三折索引](splits.csv)。旧训练、验证、测试样本重新分折，属于探索性比较。历史实验保持原样。以五字段为主，2、3、8、12 为敏感性分析。各折等权，sd 为三折样本标准差，不能推断显著性。

|队列|样本|类|字段|分组规则|留出数量|
|---|---:|---:|---:|---|---|
|X-IIoTID|19619|19|16|原始候选向量指纹|6558 / 6623 / 6438|
|Edge-IIoTset ML|13470|12|14|双向地址与端口组合|4535 / 4462 / 4473|

每类上限 1200 条，Edge 使用[原有结构筛选](../reference_diagnosis/README.md)。索引为各自抽样后数组的零基行号。StratifiedGroupKFold，shuffle=True，随机种子 173。训练折拟合中位数填补、MinMax、分箱、粒球和选择器。随机森林 64 树、balanced、种子 173+折号，按原列序输入数值，完全相同的集合在同折共用模型。所有折类别完整，指定组交叉为零。分组不确保跨采集独立。[审计](audit.csv)显示变换后 X 向量重合率 0–2.39%，Edge 97.38%–97.78%。Edge 有多个等量抽样类，训练最少三攻击类会随折变化，查看 [逐类支持及召回](classes.csv) 时请结合 audit.rare。

## 四模块描述

共同第一步取训练集全局互信息最高字段。每轮在已选字段上重新构球，按分数最大值选择下一列，1e−12 内并列取原始列号最小者。预算即使遇到全零分也填满。

|方法|粒球生成|候选编码|冗余控制|估计校正|
|---|---|---|---|---|
|V0 / V1 / V2 / V3|绝对纯度 / Gain / BIC / Gini|球内二分|逐个球内二值控制取最小|无|
|V4|Gain|训练分位数|球内二值|无|
|V5 / V6|Gain|训练分位数|同分位数编码|无 / 条件置换五次|
|V7 / V7_corrected|Gain|球内自适应分位数|同编码|无 / 条件置换五次|
|absolute / bic / gini / geometry|相应规则或纯几何|训练分位数|同编码|无|
|equal_m / random|按同前缀 Gain 叶数做 K-means / 置换组号|训练分位数|同编码|无|
|no_control|Gain|训练分位数|无|无|

最小叶 32，深度上限 10，最多 15 次二均值迭代，绝对阈值 0.93，Gain 下限 0.07，Gini 降幅大于 0.01。分位数至多 10 箱。fixed_ 固定 CMIM 前四列只比较第五步。另有 MI、项目版 CMIM（含全局得分上限）、联合 CMI、全字段。独立诊断 E1、E2 未列作算法版本。

## 五字段结果

|方法|X-IIoTID Macro-F1|Edge Macro-F1|
|---|---:|---:|
|V0|.7543|.4319|
|V1|.7543|.4307|
|V2|.7503|.4319|
|V3|.7434|.4307|
|V4|.7480|.4225|
|V5 / V6 / V7|.7626|.4319|
|无冗余控制|.7448|.4215|
|CMIM|.7626|.4319|
|联合 CMI|.7643|.4319|
|全字段参照|.7938|.4319|

[汇总及折间标准差](summary.csv) · [逐折选取顺序与指标](scores.csv) · [逐步熵、分组与并列](trace.csv)。V5 与 CMIM 六折五字段集合逐一相同，顺序可不同。X 第五步三折各只有一球，候选子球之一不足 32，几何可行性检查先于 Gain 判定。此时球编号为常量，无法提供局部信息。

Edge 第五步有 16、19、21 球，剩余熵约 2.20–2.26 bit，但 10 个候选得分全零。[逐字段分解](edge_probe.csv)中 http.content_length 三折分别有 23、23、20 个训练取值，均退化为一个箱，最后靠列序入选。tcp.connection.fin 球内原始增益均为正，加入 tcp.flags 控制后降到零。零增益说明当前编码与估计器无法区分，不能推出原始数值对森林无用。纯球不贡献类别熵下降，混合球也未必有候选能解释其剩余熵。

## 追加的尺度敏感性分析

[相同三折对照](robust/summary.csv)只改变统一编码系列的构球输入，训练中位数居中，除以四分位距（小于 1e−8 时用 1），截到 ±8。评分分箱和森林仍使用原 MinMax 输入。X 第五步叶数为 22、27、15，V5 五字段 .7824，V5-BIC（表中 bic）.7900，纯几何 .7677，同组数 K-means .7666。V5 相比主设置两折上升一折略降。固定 CMIM 前四列后 Gain 与纯几何每折选择相同，均为 .76935。Edge V5 仍为 .4319，仍全部并列。属于观察主结果后追加的分析，不能据此宣称监督粒球独立占优或重新挑选主结果。

## 复跑

在 gb_feature_selection 目录使用项目虚拟环境，准备已有 data/pilot19/sample.csv（可用 scripts.xiiotid_pilot 重建）与上级 datasets 下的 ML-EdgeIIoT-dataset.csv。源文件摘要与软件版本见 [meta.json](meta.json)。以下命令使用新目录以保护已有记录。

```powershell
python -m scripts.industrial_cv3 --out runs/cv3_new
python -m scripts.audit_cv3 --out runs/cv3_new
python -m scripts.cv3_edge_probe --out runs/cv3_new
python -m scripts.industrial_cv3 --robust-geometry --out runs/cv3_new/robust
python -m scripts.audit_cv3 --out runs/cv3_new/robust
```
