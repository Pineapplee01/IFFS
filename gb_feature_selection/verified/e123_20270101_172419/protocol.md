# 复现与证据目录

[主报告](README.md) · [交互图](explore.html)

服务器隔离根目录为 ~/panyunze/projects/IFFS/gb_feature_selection/runs/e123_bfaOtibt 。本次在该目录建立代码副本，沿用服务器上的原始数据、references、safe_full 和 P1 路径链接。未在服务器主源码目录替换脚本。开跑前比对了原入口、建球、评分、数据注册、自然约简上下文等关键文件哈希。两次初始启动缺少副本中的 references 链接和 verified 父目录，已在副本补齐，失败目录和四例试跑均不纳入汇总。

正式记录位于隔离根下的 gb_feature_selection/runs/ 中。

| 用途 | 目录 | 验证 |
|---|---|---|
| E3 | full3_20270101_172419_2010277 | 120 个进程配置，480 行累计计时。全量默认参数每一步与冻结前 12 列一致 |
| E1、E2 | full3_20270101_172648_2015991 | 120 个 RF 拟合任务，300 条分区记录，4,035 条置乱记录，1,621 条可供筛选的锚点对 |
| 来源诊断 | full3_20270101_172750_2018432 | 6 次来源留出，共 24 条 |
| 严格匹配 | full3_20270101_173134_2028910 | 92 个复验任务，逐次检查改值条数和 RF 基线 |

上游冻结目录分别为 full3_20261231_001413_1277185 和 full3_20270101_002949_1523601。X 原始 SHA-256 为 7b9290057ee42e784da3c0d84b781815502c9205c74175c96374e71a5ffd98a0，Edge 为 53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a。选择训练编码按折与冻结表示比较。V5 与 P1-BIC 的总贡献在 1e-8 bit 内复现原评分。P1-BIC 使用 P1 的 refit 前缀与 GB 候选，在完整训练折上评估。以同一有序输入列重拟合的 RF 用于本批干预，干预损失只在本次重拟合内做差。

## 服务器复跑

在已有依赖和冻结目录的隔离副本根目录运行。入口使用 gb-demo 环境、单线程数值库、禁用 GPU、nice 18 和空闲 I/O。E3、分区和严格匹配的最大工作进程数分别为 8、16、12。计时数据受共享机状态影响。每次入口均新建目录。不要在原结果上重复导出。

```bash
bash gb_feature_selection/scripts/run_a100.sh --e123-cost
bash gb_feature_selection/scripts/run_a100.sh --e123-regions
bash gb_feature_selection/scripts/run_a100.sh --e123-shift
# 将 REGION 设为本次 regions 输出的 runs/full3_... 路径
bash gb_feature_selection/scripts/run_a100.sh --e123-matched "$REGION"
cd gb_feature_selection
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
~/miniconda3/envs/gb-demo/bin/python -B -m scripts.e123_export "$REGION" space
~/miniconda3/envs/gb-demo/bin/python -B -m scripts.e123_export "$REGION"
```

## 本地核验

本地只保留汇总 JSON、统计表和图。四个子目录 cost、regions、shift、matched 对应上表。regions 内保存逐球编号、训练数、留出数、训练贡献和留出贡献，干预逐类召回变化顺序见同条记录 labels。anchors 是跨种子折对，exact 同时要求有序前缀、候选和控制项一致。交互图采用训练集二维中心递归裁剪，终止原因只列整棵树汇总。全量分区和严格匹配的压缩包均比对传输前后 SHA-256。

在本地项目根运行以下命令。依赖 Python、NumPy、Matplotlib 和中文字体。配套归档的 code 目录也包含同版分析脚本，服务器复跑仍需要项目原有依赖及服务器冻结输入。

```powershell
python gb_feature_selection/scripts/e123_summary.py gb_feature_selection/verified/e123_20270101_172419
python gb_feature_selection/scripts/e123_figures.py gb_feature_selection/verified/e123_20270101_172419
```

