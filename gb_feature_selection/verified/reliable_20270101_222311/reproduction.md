# 评估与复核

本轮仅在 a100 的独立目录运行。没有更改服务器原工作树的启动器、既有实验结果或在跑进程。新任务禁用 GPU，训练与选列限制单进程内部线程，主评估最多 8 个低优先级工作进程。服务器已有代码和本地模块结构不同，执行时以隔离代码快照为准。

## 输入

- 原始文件与冻结注册表都经 SHA-256 检查。Edge 的输入为 157,800 行，去除完全重复行后 156,986 行。X 的输入为 820,834 行，去重后 814,612 行。未截断、未按类采样。沿用 [Edge 划分](../holdout_20270101_212325/Edge.json) 和 [X 划分](../holdout_20270101_212325/X.json)，保留冲突标签组，五种子均做整组互斥和类别覆盖检查。
- 训练、验证、测试目标比例为 70%、10%、20%。种子为 42、123、2024、3407、7777。训练集内部按原分组置乱分半，不改变外层划分。训练集拟合预处理、分箱和全部选择器。各候选字段集合共用 64 棵树的随机森林和 balanced 类别权重，按本次验证集 Macro-F1 从深度 20、不限制中选择，平局取 20。
- 原 P1 在 100 个条件中逐项重算 CMIM 前缀、粒球数量、末步增益和选列，并与 [上一轮](../holdout_20270101_212325/results.csv) 核对。已知同一划分、任务和字段集合的模型沿用锁定深度。主预算为做干预而重新拟合的既有模型，必须复现原验证分数和完整测试混淆矩阵。已知扩展预算的完全相同字段集合直接复用先前记录。

## 服务器产物

相对 `~/panyunze/projects/IFFS/gb_feature_selection/runs/reliable_ZJNcQ0e5/` 的路径如下。

|内容|路径|
|---|---|
|严格逐层停止的训练诊断|gb_feature_selection/runs/reliable_20270101_221900_2356995|
|修订后的代码工作区|v2/gb_feature_selection|
|锁定选列及路由|v2/gb_feature_selection/runs/reliable_20270101_222311_2369205|
|模型与干预|v2/gb_feature_selection/runs/reliable_20270101_222421_2369919|
|补充 Stop 结果|v2/gb_feature_selection/runs/extended|
|共同测试样本、最高球画像和交换|v2/pair.csv、v2/profiles.json、v2/top.json|

第一版末端合并检查误把合并前的停止计数与合并后球数直接比较，断言触发后停止。修正为“合并前终止节点数等于合并后球数加合并次数”，新建结果目录从头运行，失败目录未参与统计。

主批 260 条包含 20 组数据集、种子和任务，每组有 5 个主预算方法及两个方法各 4 个扩展预算。补充 80 条是 Stop 的扩展预算。共 340 条条件记录，不能称作独立训练 340 次。同一字段组合复用，主批有 66 个新写入的模型配置锁，补充批有 10 个。额外最高球交换只核对已有模型，不重新调参。路由、训练特征缓存和原始样本保留在服务器。这里只有指标、字段名、聚合计数和各球解释信息。

## 重跑入口

从包含冻结数据的项目根目录运行以下命令，每次新建目录。选择完成后将第一条命令输出的相对目录作为第二条命令的参数。后续分析以 gb_feature_selection 为工作目录，用 gb-demo 环境。示例中的 SEL 和 EVA 为新输出的相对路径，禁止复用已有目标目录。

```bash
bash gb_feature_selection/scripts/run_a100.sh --reliable-select
bash gb_feature_selection/scripts/run_a100.sh --reliable-eval "$SEL"
cd gb_feature_selection
export IFFS_REGISTRIES="$HOME/panyunze/projects/IFFS/gb_feature_selection/runs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py="$HOME/miniconda3/envs/gb-demo/bin/python"
nice -n 18 "$py" -m gbfs.holdout.reliable_extended "$SEL" "$EVA/extended"
nice -n 18 "$py" -m gbfs.holdout.reliable_overlap "$SEL" "$EVA/pair.csv"
nice -n 18 "$py" -m gbfs.holdout.reliable_profiles "$SEL" "$EVA/profiles.json"
nice -n 18 "$py" -m gbfs.holdout.reliable_single "$SEL" "$EVA" "$EVA/top.json"
```

本地验证以本目录中既有的 runs 和 extended 子目录为输入。从 gb_feature_selection 运行 `python -B reports/reliable_verify.py verified/reliable_20270101_222311`，再运行 `python -B reports/reliable_view.py verified/reliable_20270101_222311`。汇总程序核对样本量、测试混淆矩阵、验证选参、前缀和贡献和式。核验使用的原始记录位于 runs 下按数据集、种子和任务命名的 20 个目录。训练权重及两个方向的估计见 locked.json，测试干预见方法名加预算的 JSON。每个运行内粒球编号独立，不能跨种子直接对比编号。
