# 从论文任务到工业流量的粒球诊断 · 2026-12-14

[上一轮预算和粒度实验](../followup/README.md) | [本轮计划](PLAN.md) | [按分类器汇总](paper_comparison.csv) | [逐折字段](real_context.csv)

**判断**　先保留现有主方法。论文里粒球承担的任务不同。已有固定预算表不足以评价完整 SFS-GBC，本轮也没有找到值得替换默认方法的稳定优势。下文区分原文报告、作者代码组件和本项目的探索。交叉验证均值只描述这些划分，没有将重叠训练折当作独立样本检验。

## 1　论文为什么用粒球

- SFS-GBC（Two-Stage Geometry-Driven Framework，第 10 页表 VI）用 GC 排序，再按类构球，用类内紧致与类间分离决定是否接纳候选。原文五数据集消融平均准确率为完整 0.8795、仅 GC 0.8560、去 GC 0.6817。原文有正向证据，比较同时涉及搜索策略。旧表的固定预算路径截断了 [GC 排名](../../../references/SFS-GBC/MAIN#L291)，第二阶段的拒绝决定不影响该排名。已给旧表加更正，并在新运行的截断结果标记来源。
- GBDH-FS（TKDE，第 9、12 页表 VIII、图 10）用球心和样本数构造带权超边，旨在压缩关系计算并表达高阶差异。原文 25 个数据集四分类器平均准确率为 86.44%、83.58%、84.74%、88.92%，有超图变体对照。这里未重测加速，也不能由分类准确率推出加速。
- FGFSD（TFS，第 9–12 页）在噪声及模糊标签下用粒球描述类内外结构，并引入强化学习搜索。本地 [fgfsd.py](../../../references/FGFSD/fgfsd.py) 的选择路径做 SIG 预筛与 SVM 子集搜索，未执行 DQN，选择器也未利用模糊掩码。不能把这个路径称为完整论文方法。
- GBCFS（Open Continual Feature Selection，第 8–11 页）将历史粒球用于新类识别和知识更新。静态 GBNRS 只覆盖约简环节。Ze-MGM（第 14、16 页）关心标签缺失下的多粒度熵，未作为直接粒球基线，也未复跑。论文页码按本地 references 下对应 PDF 计。

## 2　完整方法和同基数排名

[数据核对](source_check.csv)逐类比较特征向量多重集合，数值保留八位小数，允许标签重命名。[Wine](https://archive.ics.uci.edu/dataset/109/wine)、[Sonar](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks)、[WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)通过。本地 GBRS 的 Glass 特征一致但标签分区不符，排除该试跑，改读 [UCI Glass](https://archive.ics.uci.edu/dataset/42/glass+identification) 并去 ID。原文件未修改。

每折在训练数据调用作者 MAIN，λ=0.96，σ=1.3，用完整算法返回的 k 截断同折 GC 排名。下游训练折 MinMax，KNN(5)、深度 10 的 CART、GaussianNB 等权平均准确率。Wine、Sonar 属于原消融数据，分层十折重复三次。其余扩展数据各十折一次。Glass 最小类仅 9 条，部分十折评估缺类。固定参数、训练折内选择和数据范围均有别于原表。

|数据|平均 k / 总数|完整|GC 同 k|全字段|
|---|---:|---:|---:|---:|
|Wine|8.23 / 13|0.9286|0.9334|0.9419|
|Sonar|52.70 / 60|0.7403|0.7407|0.7315|
|WDBC|27.10 / 30|0.9456|0.9491|0.9467|
|Glass|8.00 / 9|0.6012|0.6055|0.5890|

Wine 完整方法相对同 k 排名，CART 提高 1.08 个百分点，KNN 下降 2.48 个百分点。σ=0.5 仅复核第一轮十折，Wine、Sonar 平均差分别为 −1.67、−1.47 个百分点。完整方法在 Sonar 保留近 53 列，不能与预算 5 直接比较。同表后缀 5 的列另做固定预算比较，包含原项目冗余控制。此处检验第二阶段的增量，无法单独分离球形和评价函数的贡献。

### 作者代码组件

[逐折结果](components.csv)采用训练折内选择、分层十折、固定参数。联合 CMI 使用同折同 k。不同任务之间不合并分数。

|路径|数据|平均 k|组件 ACC|联合同 k|全字段|
|---|---|---:|---:|---:|---:|
|GBDH-FS|Glass|6.3|0.6096|0.6249|0.5996|
|GBDH-FS|WDBC|2.9|0.8405|0.9091|0.9539|
|FGFSD 无 DQN|Wine|3.9|0.9549|0.9333|0.9611|

GBDH-FS 从作者 notebook 提取函数，最小样本参数 10、θ=0.5，KNN、NB、CART、SVC 平均。Wine 只在训练折施加 10% 噪声与 10% 模糊化，移除掩码行，干净留出折以标准化 SVC(C=5) 评价。观察到少字段可接近全字段，无法归因于强化学习。

[Zoo 类到达](zoo_transfer.csv)使用作者 GBNRS 路径，初始 60% 类，余下单批到达，三折重复三次。以完整训练折标签重训 KNN 衡量字段质量。初始 3 列 0.7792，迁移 4 列 0.7720，全 16 列 0.9276。九次更新均只产生一个伪类，需复核 [DBSCAN 的噪声计数](../../../references/CFS/open_learning_gbnrs.py) 对初始空标签的处理。静态约简一次为空，保留缺失，不做九折等量比较。这些结果不能代表完整持续学习性能。

## 3　先隔离分组作用，再验证稀疏加权

沿用[方案](PLAN.md)，训练折 MinMax、候选统一至多十箱，移除逐字段最小冗余校正以隔离分组效应。共同第一列后自由选择至 5 列，另固定 CMIM 前四列只替换第五步。几何树最小叶 32，同前缀 K-means 匹配几何叶数，随机组打乱叶标识保留组大小。混合分数为 (1−s)×联合增益 + s×几何增益，s 是联合单元少于 5 条的训练样本占比。五折、64 树平衡随机森林，相同字段按原列序评估。下表为自由路径 [Macro-F1](context_mean.csv)，最后一列为固定前缀稀疏率。

|数据|CMIM|联合|几何|监督|K-means|随机|混合|固定 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Wine|.9837|.9507|.9726|.9726|.9779|.9837|.9617|100%|
|Sonar|.7695|.7450|.7594|.7757|.7576|.7205|.7463|100%|
|WDBC|.9514|.9568|.9513|.9422|.9512|.9346|.9551|99.78%|
|Glass|.6442|.7055|.6909|.6909|.6909|.7176|.6803|96.96%|
|Edge 子集|.4101|.4101|.4004|.3999|.4004|.3982|.4004|0.015%|

固定前缀后 Sonar 几何 .7342、联合 .7158、K-means .7352、随机 .7398。稀疏确实存在，但无法据此断言几何边界更好。Glass 同样稀疏，几何低于联合。混合方案五个数据集都没有超过两端中的较好者。Edge 的 s 虽然极小，近似平局仍可能改变入选字段。

[Edge 数据卡](edge_card.json)和[划分审计](edge_folds.csv)记录 ML 文件 157800 行，因发现时间等列格式异常，按时间字符串、点分地址格式、TCP 端口及非负统计量等筛至 119787 行，每类最多取 1200 行，共 13470 行、12 类。8753 个双向地址端口代理组无跨折重叠，无法保证采集时段独立。每折 97.27%–98.50% 的留出向量在训练中出现。14 列仅 488 种向量，按每个向量事后取最多数标签，全样本确定性映射最高准确率 48.13%，不适用于 Macro-F1 或其他总体。

固定前四列 tcp.flags、tcp.len、mqtt.msgtype、http.response 后，联合五折都选 http.content_length，几何都选 tcp.connection.fin，后者五折均低。优先核查 TCP 标志与派生位的重复信息、恢复可靠流级时长与包长统计，再在独立采集批次复核。当前子集只供诊断，未再次使用 X-IIoTID 测试集。

## 4　追加诊断，联合增益并列时怎么办

[并列审计](joint_ties.csv)显示 Wine 每折所有候选并列，Sonar 每折 56 列中有 37–56 列并列。固定前四列，以 1e−12 为容差，只在联合增益最高的候选中比较不同裁决方式。[补充实验](tie_check.csv)逐一评估所有并列候选，均匀随机列是所有候选 Macro-F1 的算术平均。没有按留出折表现挑选字段。CMIM 顺序指完整 CMIM 排名中最早的并列项。此分析在观察到并列后追加，仅作解释。

|数据|平均并列数|最小列号|均匀随机期望|CMIM 顺序|几何增益|
|---|---:|---:|---:|---:|---:|
|Wine|9.0|.9722|.9785|.9837|.9777|
|Sonar|49.6|.7158|.7394|.7651|.7396|
|WDBC|18.2|.9511|.9491|.9512|.9454|
|Glass|2.6|.7083|.6830|.6620|.6903|

Sonar 改用几何裁决比按列号高 2.38 个百分点，但比均匀随机期望只高约 0.02 个百分点。建议后续同时报告并列率、随机裁决期望、CMIM 顺序和几何裁决。保持原默认值，暂不将稀疏加权作为主线。

## 5　复核与复跑

在 gb_feature_selection 下执行。已有结果可直接运行 reference_audit 重算汇总。完整复跑需在干净副本中使用空的 verified/reference_diagnosis 输出目录，逐折文件以独占创建防止覆盖。使用项目虚拟环境，限制 OMP、MKL、OpenBLAS 各 1 线程。数据与作者依赖需单独备齐。

- 将 UCI 109、151、17、42 的原始 ZIP 分别存为 data/reference_uci/wine.zip、sonar.zip、wdbc.zip、Glass.zip，按 source_check.csv 校验。除 Glass 外训练使用仓库 GBRS 副本。
- 需要仓库 references 下的 SFS-GBC/MAIN、CFS、FGFSD 代码，以及另行取得的 GBDH-FS/GBDH-FS.rar 和支持该格式的 tar。脚本校验 notebook 首单元 SHA-256。Edge 文件 ML-EdgeIIoT-dataset.csv 置于上级 datasets 下，按数据卡校验。未随提交附加原始数据或压缩包。

```powershell
python -m scripts.reference_diagnosis wine sonar
python -m scripts.reference_diagnosis wine sonar --sigma 0.5 --repeats 1
python -m scripts.reference_diagnosis wdbc Glass --repeats 1
python -m scripts.reference_components
python -m scripts.zoo_transfer
python -m scripts.real_context
python -m scripts.reference_audit
python -m scripts.tie_check
python -m unittest discover -s tests
```
