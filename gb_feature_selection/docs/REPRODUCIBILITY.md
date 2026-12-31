# 复现实验矩阵

[本次核验](Verification.md) · [原始数据](DATA.md) · [输出样例](../verified/reproduction/README.md)

## 层次与范围

| 入口 | 从哪里开始 | 重新计算的内容 |
|---|---|---|
| `utils/verify_results.py` | 归档表 | 统计、字段频次、逐源均值、来源摘要 |
| `gbfs prepare` | 17 个原始文件 | 清洗、分组、五轮抽样 |
| `scripts.replay_archive` | 重建的数值矩阵 | 七个六候选方法重新选列，四预算、四检测器评分 |
| `scripts.score_frozen` | 重建的矩阵和历史五列组合 | 45 种方法的 RF80 与五个检测指标，选择顺序固定 |
| `gbfs swap` | 某轮训练数据 | 从 GB_local 起点穷举一换一，训练内决定，外折计分 |

## 一次运行全部 105 折

在 `gb_feature_selection` 目录，使用 Python 3.10。以下示例假设旧工程为同级目录。可改用其他目录，原件只读。`--workers` 决定并发进程数，默认 1。各进程内部限制单线程。

```bash
python -m pip install -r requirements-study.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OLD=../../gb-industrial-fs
RUN=outputs/full
python -m gbfs prepare --raw-dir "$OLD/data" --network-dir "$HOME/datasets" \
    --datasets ton profile edge farm wustl unsw cic --repeats 0 1 2 3 4 \
    --original "$OLD" --out "$RUN/prepared"
python -m scripts.replay_archive "$RUN/prepared" --original "$OLD" \
    --controls --budgets 2 3 4 5 --models RF LR KNN XGB --out "$RUN/replay.csv"
python -m scripts.score_frozen "$RUN/prepared" --out "$RUN/refit.csv"
python ../utils/summarize_replay.py "$RUN/prepared" "$RUN/replay.csv" "$RUN/refit.csv" \
    --out "$RUN/audit_by_fold.csv"
```

只有原始数据和本仓库时，去掉两处 `--original "$OLD"`，将原始文件目录指向实际路径。此时依然会对照归档表核对字段和成绩，原缓存及原决策轨迹核验标记为 False。若仅检查一折，在两条重放命令后加 `--datasets ton --repeats 0 --folds 0`，跳过仅适用于完整矩阵的汇总。完整旧工程另可用 `python -m scripts.check_fold "$OLD" ton --controls` 直接检查旧缓存。

## 协议

轮次从 0 到 4，种子依次为 17101、17203、17303、17401、17509，检测器及复核模型加测试折号。预处理在训练中拟合。每个训练折先跑最大预算，再截取各预算前缀，相同列集按原位置升序拟合。相同训练数据、种子和模型下复用重复列集的结果。

- RF80 使用 balanced_subsample。LR 使用 balanced，迭代上限 1,500。KNN 为 5 邻居和 brute。XGBoost 使用 40 棵树、深度 4、学习率 0.15、hist、128 个分箱和训练类频数平衡权重。Linux 已测 XGBoost CPU 2.1.4。
- 七方法重放对比每一步已有列、入围名单、胜出列、全部初筛分数和四项复核成绩，浮点绝对误差上限为 1e−10。每个预算另比对列序和外折 Macro-F1。固定组合对比 Macro-F1、准确率、平衡准确率、正常误报率、攻击宏召回。外折误差须小于 1e−6 个百分点。
- 同源额外留出、RF500、不同搜索策略和原包全部合成情景沿用历史档案，不混入本次外折复跑。训练内交叉复核使用重复的共同前缀，只有外折适合评价最终选择效果。

## 读懂一次运行

`config.json` 记录实际配置。`data_card.json` 记录字段、类别和数据指纹或合成生成规则。`run_meta.json` 记录依赖版本、计算时间与表格摘要。`report.html` 在本地浏览器打开，可展开字段和复核过程。`python -m gbfs report 运行目录` 校验记录后重新生成报告。

| 文件 | 口径 |
|---|---|
| selected_features.csv | 每折每方法每预算的有序列号及字段名，列号从 0 起 |
| candidate_scores.csv | 逐轮所有剩余候选的全局 MI、初筛分和入围状态，首列直接按 MI 选 |
| selection_trajectory.csv | 前缀、胜出字段、初筛分、两个半组的区域数和候选 |
| validation_scores.csv | 两个验证方向各自的 ET 与 LR Macro-F1，均值及胜出标记 |
| metrics.csv、comparison.csv | 逐折成绩和同方法、同预算、同模型折均值 |
| feature_frequency.csv | 本次实际运行的折数中各入选字段出现的次数，未选字段不列出 |
| exchange.csv | 一换一的删除位置、换入字段、替换前后训练分和是否被采用 |
| mechanism.csv | 已知背景命中、自主命中、完整组合命中和独立模拟测试成绩 |

直接排序的过滤基线只输出最终列序和检测成绩。候选表追踪带分半或复核的路径。单次 CLI 成绩为 0–1 比例，归档主表和重放误差使用百分制。
