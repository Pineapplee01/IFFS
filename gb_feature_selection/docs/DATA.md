# 数据准备与核查

[七个来源和标签](../../datasets/README.md) · [输入文件指纹](../../datasets/sources.csv) · [候选字段及派生关系](../../datasets/fields.csv) · [逐折支持量](../../datasets/labels.csv)

## 使用历史来源

`gbfs prepare` 从本地读取文件，按字节数与 SHA-256 核对版本，再按字段字典和历史清洗步骤处理。输入路径支持以下两种组织方式。

- 所有文件平铺在 `--raw-dir`，命名与 sources.csv 一致。
- 使用原工程目录时，前五个来源位于 `--raw-dir`，另指定 `--network-dir`，其下分别为 `UNSW-NB15/raw/{train,test}.csv` 和 `CIC-IDS2017/raw/MachineLearningCVE/` 的八张 CSV。

原工程输入为 X-IIoTID、TON_IoT、WUSTL 的三个 ZIP，Edge 的一张 CSV，Farm 的三个月文件，以及两个通用来源的十张 CSV。ZIP 直接读取，无需解压。版本不同请走自有数据入口，以免跨版本混用结果。

1. 按候选字典抽取字段并处理缺失。TON_IoT 的计数、比例与速率沿用原公式，分母无效时取 0。Farm 的负值和非有限数置为缺失。Edge 与 Farm 沿用按完整候选向量支持筛类的历史口径。
2. 对相同完整数值向量分组，先分配支持组数较少的类别。每个向量整体分到一折。在各折内按类别支持抽取 6,000 行，先尽量保留每类 15 行，再按余量比例抽取。后续重复对组编号重新排列。
3. 输出 `来源/r轮次/folds.npz` 和 `data_card.json`。每轮 18,000 行，保存数值、标签编码、列名、类名、向量编号、源行号和折号。数据卡记录摘要、类别计数和种子。`--original` 会逐项核对原缓存中的七个数组，缺失值位置也须相同。

数据包含记录级数据，放在本地 `outputs/` 下。仓库样例仅保留统计表、列名、数字摘要和配置。各来源依次准备，CIC 读取时内存占用最高。

## 使用自有流量 CSV

[示例数据](../examples/synthetic.csv)和[配置](../configs/benchmark.json)展示格式。`features` 按原列顺序显式列出允许的非负数值字段，排除端点、ID、时标、攻击标签和任何标签派生列。列名不能包含竖线。空值按各训练组中位数填补。训练半组整列缺失、无穷值或负值会触发报错。

`label` 指定多分类标签列，按字符串读取。可指定字符串 `normal_label` 计算正常误报率和攻击宏召回。`fold` 指定预分好的 0、1、2 三个折，各折须覆盖相同类别。先在数据准备阶段处理会话或时间隔离。工具报告跨折重复向量数，不会重新分配自有折号。

从工程子目录运行。`--schema` 只读取字段列表、标签、折号和正常类。预算扫描也可使用同一份白名单。

```bash
python -m gbfs benchmark --csv data/flows.csv --config data/experiment.json
python -m gbfs ablation --csv data/flows.csv --schema data/experiment.json
python -m gbfs sweep --csv data/flows.csv --schema data/experiment.json --budgets 2 3 4 5
```

原始候选向量完全相同的行不跨折，仍可能存在同会话、同设备、填补后重复或时间交叉。详见[历史数据审计](../verified/07_trustlab/DATA.md)。
