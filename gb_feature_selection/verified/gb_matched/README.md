# 全量、同折粒球对照

主表见 comparison.xlsx。主预算 5，扩展 8。X 新增结果为种子 42 的三折，Edge 为 42、123、2024、3407、7777 各三折，另有 42 的单起点检查。matched42.csv 可用于两数据集同种子比较，edge15.csv 仅用于 Edge。results.csv 含 132 行补充结果，包含同一排名在不同预算的评价，不能视为独立重复。文件名含 recheck 的 6 份记录只作一致性复核。

## 复现与边界

a100 超时后在已有本地原始文件上计算，没有抽样和新写数据缓存。按原实验 checks.json 比对源文件哈希，内存重建联合分组并对每折核对 splits.csv 中 .npy 的 SHA-256。保留 X 820834 行、Edge 157800 行。与上轮一致，在外层开发区拟合预处理和入选字段，再用 64 树 balanced RF、相同随机种子和原列序评价。用种子 42 的六折 CMIM 已选集合复跑，Macro-F1 与历史数值差小于 1e-8。并行任务运行耗时不用于效率排名。

- [SFS-GBC](https://doi.org/10.1109/TFUZZ.2026.3695768) 使用作者 MAIN 中的 GBFI。输入沿用本项目按列缩放的数值表，类别已转换成有序码，按数值输入。σ=1.3、λ=0.96。第一阶段在升序坐标中对邻域内的 1−距离求区间和，分别计算全部样本及同类样本的质量，替代 N 平方矩阵。在两个小型一致性用例上逐项与 MAIN 验证，误差不超过 1e-10，接纳前缀相同。第二阶段按 GC 顺序迭代，保留作者 10 次二均值初始化、ICC/ICD 及接纳条件，达到 5 项停止。并非仅取 GC 前五，也未运行无预算自然停止。single start 另用单起点二均值，两套结果分开记录。
- [GBDH-FS](https://doi.org/10.1109/TKDE.2026.3716345) 调用作者 notebook 中的生成、重叠处理、散度、超边与约简代码。θ=0.5，最小分裂规模改为训练行数的 5% 向上取整，控制球对张量与超边存储。原 notebook 使用 2–20，故本轮为粗粒度适配。保留其原有标签 1 对其余类别的种子初始化方式。报告该设置的自然输出和按约简顺序截取的 5/8 项，不能将截断成绩归为完整算法。results.csv 里三行复用同一排名时间。
- [GBNRS 组件所在仓库对应论文](https://doi.org/10.1109/TKDE.2024.3428485) 使用本地 CFS/GBNRS.py 的 GBList、全局重聚类、逐个删列 re_division。最小规模 5%，保留混合球，固定原球集，每次独立删除一列，按删除后平均纯度从低到高取 5 项。没有执行作者重新构球的递归约简或持续学习，不能作为完整 GBNRS 或 GBCFS 成绩。原生 GBNRS、ReliefF 未完成。
- mRMR 使用差值准则，JMI 使用联合信息之和，均在训练折按上轮信息码计算。所有新增基线只报告 RF。原始三分类器和不同预算数据另在表格中展示，未在本轮对新基线运行 XGBoost 和 MLP。

## 复现命令

在 gb_feature_selection 目录运行，依赖已有 references、datasets、verified/safe_full 和能读取 RAR 的 tar。运行前保留既有结果，重新运行时脚本跳过同名结果。修改配置应另建结果目录。

```
python -B -m scripts.gb_matched Edge,X 42 GBDH GBDH8 SFS5 SFSlite GBNRSproj mRMR JMI recheck
python -B -m scripts.gb_matched Edge 123,2024,3407,7777 GBDH GBDH8 SFS5 GBNRSproj mRMR JMI
python -B -m scripts.gb_compare_report
```

报表依赖 openpyxl。原始实验见 ../safe_full。主表不混合 70/10/20 与三折分数。比较对象使用固定参数，未在内层验证集做同等调参。不同折共享样本，不做独立显著性推断。
