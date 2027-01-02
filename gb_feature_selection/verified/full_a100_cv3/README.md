# a100 全量三折实验

只使用指定源目录中的两份原始文件。所有行各留出一次。主预算为 5，主指标为三折 Macro-F1 等权平均，± 后为折间样本标准差。各折共享训练数据，不作独立显著性推断。

## 数据与划分

|文件|行数|类别|候选字段|分组数|三折留出数|变换后留出向量在训练中出现的比例|
|---|---:|---:|---:|---:|---|---|
|X-IIoTID dataset.csv|820834|19|16|414657|273611 / 273612 / 273611|0.00% / 0.43% / 0.00%|
|edge.csv|157800|15|14|71741|52637 / 53237 / 51926|99.63% / 99.17% / 99.05%|

X 按填补前数值向量分组。Edge 为 ML 表全部 15 类，按原始双向端点与端口组合分组，未拼接 DNN 表或从 PCAP 重建。DDoS_UDP 和 MITM 的 15712 行时间列格式异常，保留原表字段位置，组键只能作为代理。重复向量和列错位可能影响结果。划分组间零重叠不保证会话、设备或时段独立。未按类截断，未过滤 TCP，未沿用旧研究子集。

每折按训练中位数填补，训练 MinMax 变换，分位数至多十箱。分类器为 64 树 balanced 随机森林，输入按原始列序，种子 173 加折号。同一折同一字段集合复用分类器。首次选择采用全局互信息。robust 仅将构球输入改成中位数居中、四分位距缩放及 ±8 截断。基线与全字段不依赖构球尺度，只计算一次。

## 四模块与比较方法

|版本|粒球生成|候选编码|冗余控制|估计校正|
|---|---|---|---|---|
|V0/V1/V2/V3|绝对纯度/Gain/BIC/Gini|球内二分|二值最小条件增益|无|
|V4|Gain|全局分位数|球内二值控制|无|
|V5/V6|Gain|全局分位数|统一编码|无/条件置换五次|
|V7/V7_corrected|Gain|球内自适应|统一编码|无/条件置换五次|
|geometry/equal_m/random|几何/同组数 K-means/打乱组号|全局分位数|统一编码|无|
|absolute/bic/gini|对应停止规则|全局分位数|统一编码|无|
|no_control|Gain|全局分位数|无|无|

fixed_ 前缀固定 CMIM 前四列，只选第五列。阈值和上轮一致，最小叶 32，深度 10，绝对纯度 0.93，Gain 阈值 0.07，Gini 阈值 0.01。并列按原列序取第一项。

## 五字段和全字段参照

|构球尺度|方法|X-IIoTID|Edge-IIoTset|
|---|---|---:|---:|
|minmax|CMIM|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|MI|0.62435 ± 0.03271|0.39626 ± 0.05492|
|minmax|V0|0.57670 ± 0.06660|0.40350 ± 0.05504|
|minmax|V1|0.46243 ± 0.03252|0.40348 ± 0.05500|
|minmax|V2|0.58138 ± 0.07123|0.40350 ± 0.05504|
|minmax|V3|0.57735 ± 0.08119|0.40348 ± 0.05500|
|minmax|V4|0.64058 ± 0.03311|0.39768 ± 0.05520|
|minmax|V5|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|V6|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|V7|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|V7_corrected|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|absolute|0.59456 ± 0.03703|0.40358 ± 0.05497|
|minmax|all|0.63841 ± 0.03524|0.40356 ± 0.05499|
|minmax|bic|0.59456 ± 0.03703|0.40358 ± 0.05497|
|minmax|equal_m|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|fixed_V5|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|fixed_equal_m|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|fixed_geometry|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|fixed_random|0.60057 ± 0.03859|0.40358 ± 0.05497|
|minmax|geometry|0.59456 ± 0.03703|0.40358 ± 0.05497|
|minmax|gini|0.59456 ± 0.03703|0.40358 ± 0.05497|
|minmax|joint|0.60053 ± 0.03195|0.40358 ± 0.05497|
|minmax|no_control|0.62435 ± 0.03271|0.39743 ± 0.05543|
|minmax|random|0.60057 ± 0.03859|0.40358 ± 0.05497|
|robust|V5|0.60365 ± 0.03419|0.40358 ± 0.05497|
|robust|V6|0.60365 ± 0.03419|0.40358 ± 0.05497|
|robust|V7|0.60154 ± 0.03718|0.40358 ± 0.05497|
|robust|V7_corrected|0.60154 ± 0.03718|0.40358 ± 0.05497|
|robust|absolute|0.60481 ± 0.03240|0.40358 ± 0.05497|
|robust|bic|0.61503 ± 0.02026|0.40358 ± 0.05497|
|robust|equal_m|0.57329 ± 0.04509|0.40358 ± 0.05497|
|robust|fixed_V5|0.60365 ± 0.03419|0.40358 ± 0.05497|
|robust|fixed_equal_m|0.58684 ± 0.06008|0.40358 ± 0.05497|
|robust|fixed_geometry|0.60365 ± 0.03419|0.40358 ± 0.05497|
|robust|fixed_random|0.60057 ± 0.03859|0.40358 ± 0.05497|
|robust|geometry|0.60425 ± 0.03321|0.40358 ± 0.05497|
|robust|gini|0.59303 ± 0.04555|0.40126 ± 0.05708|
|robust|no_control|0.60864 ± 0.02776|0.39721 ± 0.05486|
|robust|random|0.60057 ± 0.03859|0.40358 ± 0.05497|

## V5 第五步

|数据|尺度|折|叶球数|剩余熵 bit|最高分 bit|并列数|选择顺序|
|---|---|---:|---:|---:|---:|---:|---|
|Edge|minmax|1|7|2.78959|0.000000|10|tcp.flags → tcp.len → mqtt.msgtype → http.response → http.content_length|
|Edge|robust|1|27|2.40303|0.000000|10|tcp.flags → tcp.len → http.response → mqtt.msgtype → http.content_length|
|Edge|minmax|2|6|2.82572|0.000000|10|tcp.flags → tcp.len → mqtt.msgtype → http.response → http.content_length|
|Edge|robust|2|26|2.44822|0.000000|10|tcp.flags → tcp.len → http.response → mqtt.msgtype → http.content_length|
|Edge|minmax|3|2|3.25084|0.000000|10|tcp.flags → tcp.len → mqtt.msgtype → http.response → http.content_length|
|Edge|robust|3|17|2.39060|0.000000|10|tcp.flags → tcp.len → http.response → mqtt.msgtype → http.content_length|
|X|minmax|1|2|2.36585|0.417842|1|Duration → Scr_bytes → Scr_pkts → Des_ip_bytes → total_bytes|
|X|robust|1|23|1.73010|0.314435|1|Duration → Scr_bytes → Scr_pkts → Des_ip_bytes → is_syn_only|
|X|minmax|2|1|2.45347|0.452586|1|Duration → is_syn_only → Scr_bytes → Des_ip_bytes → total_bytes|
|X|robust|2|19|1.48594|0.171819|1|Duration → is_syn_only → Scr_bytes → Des_ip_bytes → total_bytes|
|X|minmax|3|1|2.45347|0.457342|1|Duration → is_syn_only → Scr_bytes → Des_ip_bytes → total_bytes|
|X|robust|3|29|1.28231|0.168584|1|Duration → is_syn_only → Scr_bytes → Des_ip_bytes → total_bytes|

[汇总](summary.csv) · [逐折字段与指标](scores.csv) · [逐类召回](classes.csv) · [选择轨迹](trace.csv) · [组隔离审计](audit.csv) · [校验清单](checks.json)

详细字段、缺失数量与版本见 X.json 和 Edge.json。两个 fold.npy 向量以原 CSV 数据行顺序记录留出折。rare 为训练样本最少三个攻击类别的平均召回。只比较同一划分，旧子集分数不可与本表直接相减。
