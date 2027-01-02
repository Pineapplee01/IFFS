# 课题一 · 粒球局部条件增益与固定预算特征选择

[目录、依赖与命名规则](ARCHITECTURE.md)

全量工业数据的默认入口见 [字段资格与自动转换](docs/semantic_cv.md)。原 Edge 14 列、X 16 列名单仅用于显式历史复现。

输入：正常流量和已知攻击类型的多分类表格；输出：依次入选的字段、冻结的随机森林、逐类指标及可追溯的球内计数。**合成 demo 不代表工业数据实验结果。** 入选字段达到预算后停止，无神经门控。两篇课题各自可解压运行，本项目不依赖另一个目录。

## 1. 首次运行

在包含本 README、`gbfs/` 和 `data_io.py` 的目录打开终端。Python 3.10+；不需要 GPU。首次安装依赖后可完全离线运行。Windows 如果没有 `python` 命令，使用 `py -3` 创建环境。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m gbfs demo --data data/demo --out runs/demo
```

合成数据默认 2,400 条、4 类；快速配置使用 2 个种子、每次从原训练角色分层抽取 80%，每种方法使用相同的 64 棵树随机森林。成功后打开 `runs/demo/summary.csv`，再看 `fields.csv` 和 `trajectory.csv`。为防止覆盖结果，请为第二次运行换一个空输出目录。正式配置 `configs/study.json` 含 10 个种子和 500 棵树。记录数可用 `python data_io.py demo --help` 查看并调整。

## 2. 不同工作阶段的命令

| 目标 | 从项目根目录运行 | 产物 / 数据约束 |
|---|---|---|
| 独立创建演示数据 | `python data_io.py demo --out data/demo` | 合成 CSV、角色索引和数据清单 |
| 校验特征互补机制 | `python -m gbfs mechanism --out runs/mechanism` | `mechanism.csv`：给定正确的两个锚点与从空集贪心分别检验；可加 `--purity-mode absolute\|gain` |
| 对比两种停止规则 | `python scripts/purity_ablation.py --data data/demo --config configs/demo.json --out runs/purity_ablation` | `comparison.csv`、`paired_vs_controls.csv`、`granularity.csv`：两种规则的 Macro-F1、入选集合是否相同、叶球按原因的计数 |
| 扫描字段预算（探索性） | `python scripts/budget_sweep.py --data data/demo --config configs/demo.json --out runs/budget_sweep --budgets 3 5 7 9 12 15 18` | `sweep.csv`、`granularity.csv`：每个 k 上各方法的 Macro-F1 与叶球计数。见 `verified/exploratory/`，**非主线依据** |
| 测量选列与下游成本（探索性） | `python scripts/cost_scaling.py --out runs/cost --repeats 3` | `selection_cost.csv`、`downstream_cost.csv`：球树重建/打分/总耗时的分解，以及训练与推理成本。见 `verified/exploratory/` |
| 与粒球基线同协议对照 | `python scripts/gb_baseline_compare.py --data data/demo --out runs/gb_compare --seeds 17 37 47 --budgets 2 3 5 8` | `own_cardinality.csv`（各自基数下的精度）、`truncated_at_k.csv`（统一截断到 k）、`paired_vs_baselines.csv`。需 `references/` 下的 GBNRS 与 SFS-GBC 原实现。见 `verified/gb_baseline/` |
| 只用训练角色拟合，在验证上评估 | `python -m gbfs fit --data data/demo --config configs/demo.json --out runs/val` | 不评估测试集，冻结每个种子和方法的 RF 与入选列 |
| 验证 k 曲线 | `python -m gbfs grid --data data/demo --budgets 3 5 8 --out runs/grid` | `validation_curve.csv`；全特征参照行的实际 k 始终等于 d |
| 锁定后一次评估 | `python -m gbfs evaluate --data data/demo --run runs/val` | 在已有表追加 test 行，不重训；同一运行再次执行会报错 |
| 导出逐样本预测 | `python -m gbfs predict --data data/demo --run runs/val --method gb_purity --split test --out runs/pred.csv` | row_id、预测类和各类概率；默认取第一个种子，可传 `--seed` |
| 准备外部方法的索引和模板 | `python -m gbfs requests --data data/demo --config configs/study.json --out runs/requests` | 按种子生成原始训练 ID 与带数据指纹的模板 |

`demo` 为演示自动完成 fit 和 evaluate；真实研究请分开使用两个命令。固定 k 的补充网格仅画验证结果；如需最终测试曲线，先锁定整个网格，再分别对对应 `k_3` 等子目录执行 evaluate。predict 还能复用训练期预处理给无标签 CSV 预测，例如：

`python -m gbfs predict --data data/industrial --run runs/industrial --raw-csv unseen_flows.csv --id-column row_id --out runs/new_predictions.csv`。新 CSV 应含训练时的原始白名单字段；无需攻击标签。

## 3. 换成自己合法获取的工业数据

先用原始列名编写 `features.txt`（一行一个允许的字段）；保留攻击子类供标签使用。下例中的列名均为示例，需替换。对已有 FSNID 划分优先保留其真实 ID 或原 CSV 位置；如果一行无法对应原子类，不能据此完成多分类复现。预处理详见随附的数据说明和 `python data_io.py prepare --help`。

```bash
python data_io.py prepare --csv flows.csv --features-file features.txt --label attack_type --normal-label Normal --id-column row_id --splits original_splits.csv --out data/industrial
python -m gbfs fit --data data/industrial --config configs/study.json --out runs/industrial
```

`original_splits.csv` 为 `row_id,split`，角色名为 `train,val,test`；也支持含原始零基索引 `train_idx/val_idx/test_idx` 的 NPZ。若使用独立会话分组或时间切分，按 `data_io.py prepare --help` 替换 `--splits`，记录具体协议。主研究优先审计合格的原划分；划分、类别覆盖和会话交叉另见数据清单。筛选程序只访问当次训练样本确定选列，验证集球内计数沿用训练树与切点，测试不参与选列和调参。

**FSNID / SFS-GBC 外部基线。** 本包没有将其他算法改名为这两种方法，也不从网络安装其上游代码。研究生应先确认原 FSNID 评分和实现支持多分类。使用 `requests` 导出的每种子训练 ID 在原实现中运行。复制 `seed_17.template.json` 为 `外部目录/seed_17.json`，逐项保留模板中的 dataset_fingerprint、fit_ids_sha256、seed、task、class_names，填写 `implementation`（仓库、版本/commit）和 `selected_features`（真实入选列名）。为配置内全部种子准备对应文件：

```bash
python -m gbfs fit --data data/industrial --config configs/study.json --fsnid-dir external/fsnid --out runs/with_fsnid
```

此时每种子由 FSNID 真实返回的字段数确定 k0，并重新用同一训练子样本和 RF 评价 FSNID 入选字段。若无法直接多分类，不传 `--fsnid-dir`，自动使用预设 `fallback_k=5`，表内标为 `fixed_fallback`；不会生成 FSNID 成绩。外部 SFS-GBC 可用同格式按当前 k0 导出特征，再传 `--sfs-gbc-dir external/sfs`，列数必须一致。外部选择耗时留空，不能当成零；机器校验指纹、列名和预算，上游实跑与数据隔离由研究生复核。参考：FSNID (Westphal et al., KDD 2025) https://github.com/c-s-westphal/FSNID ；SFS-GBC https://doi.org/10.1109/TFUZZ.2026.3695768 ；CMIM https://www.jmlr.org/papers/v5/fleuret04a.html 。

## 4. 学生改哪里

```text
gbfs/
  cli.py              参数入口、固定预算网格、预测导出
  balls.py            当前字段子空间递归二分、纯度停止规则、测试样本沿原树路由
  information.py      以 bit 为单位的经验条件熵、冗余校正、Global-MI 与 CMIM
  selector.py         全局 MI 首锚、逐轮重建与加入字段、训练/验证计数
  protocol.py         训练子采样与外部特征清单校验
  experiment.py       同训练集 RF 比较、冻结模型、配对统计
  reporting.py        正常/攻击折叠指标、各类召回率、混淆矩阵
  simulation.py       交互与复制列的可控机制实验
data_io.py            独立的数据准备与清单读取
configs/              demo、study 两份 JSON 配置
tests/                回归测试
```

在当前已选字段上按欧氏距离做局部二分。根和每个子球的纯度仅来自本轮训练子样本。停止规则由 `purity_mode` 决定，两种都要能说清：

- `absolute`：节点纯度达到 `purity_limit` 即停。教科书写法，也是复现旧结果的方式。但 C 类问题上它容忍的不纯度恒为 `1 - purity_limit`，与 C 无关，所以在二分类上标定的 0.93 只在极少数近乎单类的口袋里生效。4 类快速配置实测：145 个叶球中仅 18 个由该规则产生，入选字段与 `gb_geometry` **逐位相同**，10 个种子里 9 个的 Macro-F1 差值恰好为 0——监督项等于不存在。
- `gain`（默认）：分裂带来的纯度提升小于 `1 - purity_limit` 才停。提升量是两个纯度之差，与 C 无关，任何类别数下都有工作区间：混杂节点继续分裂，已集中的节点合并。同一配置下叶球由 167 降到 71，入选集合开始与几何对照分离。

叶球按停止原因分别计数（`supervised_stops / size_stops / depth_stops / nosplit_stops`，六项之和等于叶球数）。`supervised_stops` 恒为 0 就说明监督项没起作用，`trajectory.csv` 可直接查，不必靠 Macro-F1 反推。几何版使用相同初始化、距离、深度和最小容量但不读取标签；因此**实际叶球数可能不同**，请同时查看轨迹。Equal-M 版本在它当轮的当前已选字段上先记录纯度树的组数，再用同组数普通 K-means 替代分区；其中心不用标签。首轮全局锚点使用训练等频离散的多分类 MI。其余轮次在每个球内独立使用中位数二切（并列相等值不拆开；若中位数等于最大值且非恒定，切到前一个不同值）。所有候选共用粒球及切点；某已选字段的二值编码与候选一致时，冗余校正后的条件增益为零。第 1 步以全局 MI 评分，`local_counts` 的中位数计数从第 2 步起才对应局部评分。几何对照、Equal-M 及不校正冗余在 `gb_geometry / gb_equal_m / gb_no_redundancy`。

机制数据含未观测独立均匀开关 r 和三列均匀独立二值字段 a,b,c。r=0 时标签为 a OR b；r=1 时为 2+(a XOR b XOR c)。已知 a,b 后，c 理论上提供 0.5 bit；只知道 a 或 b 时 c 的总体增益为零。复制列应有零校正增益。合成实验中从空集贪心找回 c 的次数单独报告，不预设对手一定失败。

## 5. 查看结果和约定

- `result.csv / summary.csv / paired.csv`：每方法每种子、均值/标准差、完整方法与同预算对照的 Macro-F1 配对差值/中位数 bootstrap 95% 区间/双侧 Wilcoxon。分数以 0–1 输出；需要百分点时乘 100。快速模式的两个种子仅用于跑通，不能用于论文推断。固定测试集下区间描述训练抽样波动，不代表跨工厂外推。
- `fields.csv / trajectory.csv / candidate_scores.csv`：选列及每步球数、混杂球中的样本比例、剩余类别熵、原始与校正分；`trajectory.csv` 另记 `n_leaves / stop_rule / supervised_stops / size_stops / depth_stops / nosplit_stops`，用于判断监督项是否真的在控制粒度。候选表为主方法全部候选的逐轮分数。
- `local_counts.csv`：主方法在训练/验证的相同分区和切点上，按球、字段侧及真类给出的计数；side=0 表示小于等于切点。阈值在预处理后坐标中。
- `per_class.csv / confusion.csv`：各类支持数、正确数、召回率、完整混淆矩阵。稀有类集合由固定训练角色的样本数定义，取最少三个攻击类（不足时全取），不含正常。attack_recall 是将预测折叠为正常/攻击后的检出率，与攻击子类分类正确率不同。
- `models/*.joblib / run_meta.json`：冻结的随机森林、特征顺序、类别、划分指纹、包版本、配置、耗时及种子。仅加载自己生成的 joblib。源目录非 Git 仓库时记录 commit=not-set，可自行设环境变量 `GIT_COMMIT`。
