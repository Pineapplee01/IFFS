# 从这里开始

[返回研究首页](../README.md) · [先看运行样例](verified/reproduction/README.md) · [复现实验矩阵](docs/REPRODUCIBILITY.md)

## 1　不训练，先核查结果

从仓库根目录运行。首条命令仅使用 Python 标准库。第二条会在指定路径另存六张 SVG 与三张 CSV。

```bash
python utils/verify_results.py
python utils/build_results.py --out gb_feature_selection/outputs/figures
```

`verify_results.py` 核对 101 个历史来源文件、4,725 份五字段选择及成绩、11,760 个多预算评测值、364 个逐来源均值和入选频次。`--original /path/to/gb-industrial-fs` 可额外比对原文件。`--write-frequency` 会重建历史频次表。

## 2　运行离线示例

推荐 Python 3.10。进入 `gb_feature_selection` 后运行。Windows 可用 `.venv\Scripts\python.exe` 替代下方的 `python`。已有环境可跳过创建虚拟环境的步骤。

```bash
cd gb_feature_selection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m gbfs demo --out outputs/first_run
python -m unittest discover -s tests -v
```

先看 `outputs/first_run/report.html`，再看 `selection_trajectory.csv` 和 `validation_scores.csv`。每次使用新的输出目录，避免覆盖已有实验。`python run_demo.py` 与 `python -m gbfs demo` 等效。演示用时长和标志生成简单分类任务，所有方法都可能满分。

```bash
python -m gbfs mechanism --out outputs/mechanism
python -m gbfs benchmark --csv examples/synthetic.csv --config configs/benchmark.json
python -m gbfs sweep --csv examples/synthetic.csv --schema configs/benchmark.json --budgets 2 3 5 8
python -m gbfs report outputs/first_run
```

机制实验含三个情景和十个种子。`report` 会验证已记录的输入摘要，重新生成对应目录的 HTML。准备自有 CSV 时参考[列名白名单与折号](docs/DATA.md)。

## 3　跑一次真实数据

准备符合摘要的 `ton.zip`。下例使用本工程下被 Git 忽略的 `data/`，也可以直接将 `--raw-dir` 指向原工程的 data 文件夹。

```bash
python -m gbfs prepare --datasets ton --raw-dir data --out outputs/prepared
python -m gbfs benchmark --prepared outputs/prepared/ton/r0 --out outputs/industrial
python -m gbfs ablation --prepared outputs/prepared/ton/r0 --out outputs/ablation
python -m gbfs swap --prepared outputs/prepared/ton/r0 --out outputs/exchange
```

默认第 0 折的 GB_local 五列顺序应为 `14,7,10,13,12`，RF80 Macro-F1 约 0.907397。该数值是单折回归检查。完整比较用[五轮三折协议](docs/REPRODUCIBILITY.md)。

## 4　选择合适的依赖

`requirements-tested.txt` 可运行 RF、LR、KNN 和基础测试。四模型还要安装 XGBoost，Linux CPU 的测试版本见 `requirements-study.txt`。从源码目录运行可直接使用仓库的数据目录。单独安装 Wheel 后准备历史数据，需把 `IFFS_CATALOG` 指向仓库根的 `datasets` 文件夹。
