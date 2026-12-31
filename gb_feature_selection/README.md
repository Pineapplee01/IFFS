# GB_local · 粒球局部增益与候选复核

[快速开始](START_HERE.md) · [算法和伪代码](docs/ALGORITHM.md) · [数据](docs/DATA.md) · [完整复现](docs/REPRODUCIBILITY.md) · [本次结果](verified/reproduction/README.md) · [历史实验](verified/README.md)

给定数值流量字段、多类标签和预定义的三个折，使用一个折评价，另外两个折互换训练与验证。每步选择时导出候选增益、入围名单、四次复核分数和最终字段。运行结果包括可离线打开的 HTML、逐项 CSV、数据摘要、参数和环境版本。

## 按任务选入口

以下命令从本目录运行。令 `D=outputs/prepared/ton/r0` 表示已按[数据说明](docs/DATA.md)准备的 TON_IoT 第一轮目录。除 `prepare` 与重放工具外，各命令省略 `--out` 时自动使用带时间的独立输出目录。

| 任务 | 命令 |
|---|---|
| 基础演示 | `python -m gbfs demo` |
| 已知锚点与自主选择 | `python -m gbfs mechanism` |
| 真实五字段 RF80 | `python -m gbfs benchmark --prepared "$D"` |
| 三折、四预算、四模型 | `python -m gbfs benchmark --prepared "$D" --config configs/study.json` |
| 扫描预算 | `python -m gbfs sweep --prepared "$D" --budgets 2 3 4 5 8 10` |
| 分区、估分、名额及复核消融 | `python -m gbfs ablation --prepared "$D"` |
| 五列终点一次交换 | `python -m gbfs swap --prepared "$D"` |
| 指定历史实验的汇总图 | 从仓库根运行 `python utils/build_results.py` |
| 按同目录 CSV 重建 HTML | `python -m gbfs report outputs/first_run` |

## 代码来源

| 当前模块 | 原工程 | 内容 |
|---|---|---|
| [datasets](gbfs/datasets.py) | prepare、v2/ton、benchmark/data、suite/data、suite/farm、expanded/sample | 七源清洗、分组和五轮抽样 |
| [information](gbfs/information.py)、[balls](gbfs/balls.py) | selectors_gb、partition/core | 熵、分箱、监督停止及匹配区域数的对照 |
| [filters](baselines/filters.py) | selectors_gb、benchmark/selection、jointstudy/train | 信息论、正域、GBNRS-Omega 预算适配 |
| [selector](gbfs/selector.py)、[validation](gbfs/validation.py) | v2/experiment、v4/select、v6/fusion、relative/score、jointstudy/train | 前缀、提名、两半复核和决策 |
| [evaluation](gbfs/evaluation.py) | benchmark/eval_models、run、v4/common | RF80、LR、KNN 与 XGBoost |
| [simulation](gbfs/simulation.py) | truststudy/repro/synth | XOR、Flow 和近复制干扰，改为当前分半复核协议 |
| [exchange](gbfs/exchange.py) | searchstudy/decide、review、space | GB_local 五字段起点、全邻域一次交换、允许不换 |
| [protocol](gbfs/protocol.py)、[reporting](gbfs/reporting.py) | 本次整理 | 运行记录、结果表、字段频次与离线 HTML |

## 方法标识

- 直接排序可用 `MI`、`mRMR`、`JMI`、`CMIM`、`V1`、`GBRS-POS`、`GBNRS-Omega`。后两者为预算适配版。
- 六候选半组对照为 `GB_local`、`KM_local`、`Blind_local`、`MI6_split`、`mRMR6_split`、`JMI6_split`、`CMIM6_split`。
- 额外对照为 `GB_full`、`SplitMean`、`GB_split_greedy`。适用条件和方法差异见[算法说明](docs/ALGORITHM.md)。

完整 45 种方法的固定五列可重新评分。原 TrustLab、部分历史版本及外部选择器的训练依赖旧环境。第八阶段另有多起点与其他交换策略，本工程重建了其中 GB_local 的全邻域单次交换。代码与配置的摘要见 [SOURCE_SHA256.txt](SOURCE_SHA256.txt)。
