# C1　固定分区消融的复算与验收

[运行前方案](c1_candidate_ablation.md) · [结论](../verified/c1_20270101_165113/README.md) · [结果表](../verified/c1_20270101_165113/tables.md) · [校验清单](../verified/c1_20270101_165113/manifest.json)

## 1　数据与执行顺序

正式 a100 工作区为 `~/panyunze/projects/IFFS/gb_feature_selection`。下列目录都相对该工作区。原始数据、分组索引、训练缓存和逐样本编码均留在服务器。

| 输入或产物 | 位置及用途 |
|---|---|
| safe_full | `runs/full3_20261231_001413_1277185` 的字段登记、缓存及原分组三折 |
| P1 | `runs/full3_20270101_002949_1523601` 的训练规模、前缀、分箱、基线选列及可配对的混淆矩阵 |
| P2 | `runs/full3_20270101_015029_1580841` 的开发组 A/B 归属、编码及来源校验 |
| C1 | `runs/full3_20270101_165113_1990691` 的配置、选择、外层预测、导出和复算记录 |
| C1 本地结果 | `verified/c1_20270101_165113`，保留汇总表、折级明细、交互页、静态图、校验与报告 |

正式运行使用 [run_a100.sh](../scripts/run_a100.sh) 的 `--c1` 分支，Python 3.12.16，NumPy 2.5.5，pandas 3.1.2，scikit-learn 1.10.0。服务器按训练配置并行，单模型单线程。下列命令在 a100 的项目根目录运行。每次生成新目录，不覆盖已完成的实验。运行前须核对 [checks.json](../verified/c1_20270101_165113/checks.json) 中的 `config.sha256`、P1/P2 配置及源数据文件。保留原始换行格式。

```bash
cd ~/panyunze/projects/IFFS
C1_JOBS=28 bash gb_feature_selection/scripts/run_a100.sh --c1
```

[选择和评估脚本](../scripts/c1_ablation.py)先编译本轮的 `counts.so` 并完成所有候选选择。保存 150 份 `choices.json` 的 SHA-256 到 `frozen.json` 后，才运行外层探针和 RF。每个不同的有序输入在本轮独立训练，相同输入共享预测。运行结束重新核验选择文件并导出 `derived.json.gz`。

[叶级与选列复算](../scripts/c1_audit.py)使用同一新目录，只写入 `audit_c1.json`。将下方 R 设为本次启动器打印的新目录。历史正式目录已有复算产物，无需覆盖。

```bash
cd ~/panyunze/projects/IFFS/gb_feature_selection
PY="$HOME/miniconda3/envs/gb-demo/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -n "$R" && test -f "$R/done.json" && test ! -e "$R/audit_c1.json" &&
  nice -n 15 "$PY" -B -u -m scripts.c1_audit "$R" --jobs 10
```

正式运行前的 `full3_20270101_164913_1987960` 在内部变换返回值解包处中止，已在 C1 调用处修复。随后 `full3_20270101_165028_1989341` 完成 4 个开发配置、8 个前缀、160 条记录、39 个 RF。试跑目录与正式数据完全分开。

正式日志记录的三个阶段耗时分别为候选选择 327.10 秒、冻结后的外层探针 23.29 秒、RF 训练及评价 350.66 秒。它们是多种方法共享分区并行执行的阶段用时，不能据此比较单个算法的速度。事后叶级复算与报告生成不计入三个阶段。

## 2　由派生文件重建结果

本地只需两个派生输入、冻结的源文件、P1 的 `samples.csv` 和 `folds.csv`、P2 的 `samples.csv`。保留原目录结构。分析端使用具有 NumPy、pandas、Matplotlib 和中文字体的 Python，独立指标复算器只需标准库。启用断言，勿传 `-O`。下列命令在 `gb_feature_selection` 下执行，适用于 Bash。将 `python` 指向分析环境即可。正式归档仅作输入。

```bash
set -e
R=runs/full3_20270101_165113_1990691
OUT=$(mktemp -d runs/c1_check_XXXXXXXX)
python -B -m reports.candidate_ablation_report "$R/derived.json.gz" "$OUT"
python -B -m reports.candidate_ablation_mechanism "$R/derived.json.gz" "$OUT"
python -B -m reports.candidate_ablation_tables "$OUT"
python -B -m reports.candidate_ablation_figures "$OUT"
python -B -m reports.candidate_ablation_view "$OUT"
python -B -m scripts.c1_verify "$R/derived.json.gz" "$OUT"
```

在本机相同分析环境、独立临时目录复建了 26 个文件，逐字节全部相同。其他环境中 CSV 换行、图形字体或图像元数据可能不同，首先检查数值与行数。复算命令生成数据、图和交互页，人工解读的 README 和归档清单另存。

| 核验项 | 正式结果 |
|---|---|
| 两套数据 × 5 种子 × 3 外折 × 5 规模 | 150 个开发配置，300 个固定前缀 |
| 20 个设置的评价 | 6,000 条外层记录，2,000 个种子汇总，400 个总体均值 |
| P1 七个基线 | 2,100 条同折记录一致，1,128 个可配对 RF 的混淆矩阵完全一致 |
| 独立计算 | 从混淆矩阵重算 Macro-F1、正常误报率、少数攻击召回与两类互误率，复算近复制计数、逐类贡献和配对均值 |
| 内部核验与叶归因 | 600 个内部方向，1,212 次获选候选核查，八字段 17,521 个叶 |
| 测试与浏览器 | 本地 53 项单元测试中 52 项通过，1 项依赖 Linux 计数库，a100 上 `test_safe.py` 3 项均通过。离线浏览器遍历 400 个筛选组合与 300 个逐折前缀 |

## 3　如何复查关键结论

- [逐折明细](../verified/c1_20270101_165113/folds.csv)用 `ds, seed, fold, p, k, method` 唯一定位。`p` 为开发样本比例的百分数，`k` 是加列后的总字段数。`prefix` 记录已选字段，`field` 是本次新增字段。`f1` 在 0 至 1 之间。`u`、`d`、`vs_gb` 分别为相对原前缀、joint、原 GB 的 Macro-F1 百分点差。`pair`、`far`、`rare` 按百分数报告，缺少某个少数类的折只平均实际有支持的指定少数类。
- [候选](../verified/c1_20270101_165113/candidates.csv)中 `family` 区分 GB、KM、Tree。`raw` 为开发区分组增益，`joint` 为完整联合条件增益。`ctl_a` 和 `ctl_b` 为两次内部拟合选择的控制列。`e` 和 `e0` 比较单列映射与全局众数误差，`base` 和 `restored` 是两个核验半区的加权增益。`copy`、`res`、`main` 分别记录 C、R、两者同时成立。比率和错误率在此表中用小数。
- [排名](../verified/c1_20270101_165113/ranking.csv)每个固定前缀一行。`orig`、`guard`、`joint`、`review` 为四种选择。`joint_rank_B` 与 `joint_rank_guard` 表示 joint 首选在原球内得分及降权后的名次。`guard_near` 是独立的外层可预测性探针。核验 22 次 TCP 选择时，筛选 Edge、比例 1 或 3、预算 8、`guard=tcp.checksum`。其中两次与原 GB 同选。
- [内外增益](../verified/c1_20270101_165113/gap_directions.csv)只列八字段。`fit` 与 `test` 分别为开发区及冻结分区后的外层计数。`guard` 和 `j` 表示降权首选与 joint 首选，`B` 和 `J` 表示按球号或联合编码计算增益。两者均用 bit。比较同一折同一条件下的两个字段，避免把来自不同条件的分数直接相减来判断优劣。
- [叶级汇总](../verified/c1_20270101_165113/leaf_summary.csv)中，`subset=all` 涵盖全部折，`stage=test` 为外层诊断。`mass` 是样本覆盖，`loss_share` 是合并导致的经验条件熵差份额。`pair_mass` 为进入该类停止叶且叶内同时出现两种 DDoS 的两类样本数，除以两类样本总数。份额在此表中用小数。

### 历史版本

C1 给启动脚本新增一个入口，P2 运行前锁定的是当时的文件哈希。复算 P2 时在独立工作副本中，将[归档启动器](../scripts/archived/p2/run_a100.sh)放到该副本的 `scripts/run_a100.sh`。不要替换当前启动器。已在临时目录按历史哈希复算 `reports.crossfit_report`，25 个输出文件均与原归档逐字节一致。P1、P2 舍入前数据保留原状。

