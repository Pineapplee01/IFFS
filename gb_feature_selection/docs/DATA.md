# 数据接口、原始划分复用与真实 CSV 接入

## 1. 先把工程跑通

在项目根目录执行：

```bash
python data_io.py demo --out data/demo
```

默认生成 2,400 条记录、18 列数值字段、正常与三类模拟攻击。生成器设有局部有用的包间隔指标、冗余度量和噪声字段，用于检查算法的数据流。模拟类名并非真实攻击签名；demo 指标不能用于证明工业数据上的性能。预处理后的矩阵大小为训练 1,440、验证 384、测试 576 行。若需覆盖半监督课题的 1% 或 0.5% 压力档，可显式加大样本数：

```bash
python data_io.py demo --out data/demo_large --rows 20000 --seed 42
```

最低可行预算还取决于每一类和各角色的可用记录。为防止旧模型错配，已有目录默认禁止覆盖；需要重新准备请换目录，或在确认后指定 `--overwrite`。

## 2. 接入公开工业流量，优先核查 FSNID 原始索引

X-IIoTID：[作者数据说明及数据入口](https://github.com/Alhawawreh/X-IIoTID)。它提供三个层级的标签，且包含网络、系统和告警等来源。Edge-IIoTset：[数据论文](https://doi.org/10.1109/ACCESS.2022.3165809)。FSNID：[作者实现](https://github.com/c-s-westphal/FSNID)。

从数据发布者处取得所需版本，保留原始文件，核对许可和数据字典。下面支持真实 CSV，但本项目未随包附带、也未在交付测试中声称跑过这两个公开数据集。对外对照实验用相同研究任务和索引；以前二分类结果不得直接写进多分类表。

**核查类别和字段名。** 可直接执行以下几行 Python（在 Python 会话或脚本中），查表头及候选标签层级，先找到正常类别字符串和研究所需的攻击子类。如果本地列名或正常标签与示例不同，以下命令必须据实修改。保留各类在各角色样本数，不要用测试成绩反选标签层级。

```python
import pandas as pd
path = "data/raw/X-IIoTID.csv"
cols = pd.read_csv(path, nrows=0).columns
print(cols.tolist())
label_cols = [c for c in cols if c.strip().lower() in {"class1", "class2", "class3", "attack_type", "label"}]
for col in label_cols:
    print(col, pd.read_csv(path, usecols=[col])[col].value_counts(dropna=False).to_dict())
```

**显式特征清单。** `examples/xiiotid_numeric_fields.txt` 是示例：每行一个已审核的网络字段，列名区分大小写。只采用本地版本实际存在、语义可确认且不编码答案的字段。所有标签层级、派生告警、地址、ID、端口和原始时间不进入模型。自动阻断常见名称不能替代数据字典审计。若研究会用协议等类别变量，可在清单中列出相应列并通过 `--categorical Protocol Service` 声明。当前实现按训练词表做独热编码（最多 24 个值，训练未见类别/缺失均为全零），清单中其他列按数值解析；模型接收展开后的列，并在 manifest 中保留编码列到源字段的映射。要求字段预算与物理字段一一对应时，使用审核过的纯数值清单即可，无需改算法。

**方式 A：复用稳定 ID 的原始索引（首选）。** 若 CSV 自带唯一且稳定的记录号，使用 `--id-column` 指定，并提供如下格式 `data/original_split.csv`；split 值只能是 train / val / test。

```csv
row_id,split
sample-003,train
sample-202,val
sample-120,test
```

```bash
python data_io.py prepare --csv data/raw/traffic.csv --label traffic_class --normal-label Normal --features-file examples/xiiotid_numeric_fields.txt --id-column record_id --splits data/original_split.csv --out data/real
```

若需要核查同一会话不跨集合，将 `--group-column session_id` 加入命令。解析拒绝重复 ID、重复分配、未知 ID 和明确的跨集合会话。清单未出现的源记录不会使用。若只有位置索引，将原始未排序 CSV 对应的三个一维、0 起始整数数组命名为 `train_idx`、`val_idx`、`test_idx` 并保存为 `.npz`；`--splits original_indices.npz` 即可复用。输入文件此前若发生过滤、排序或合并，必须先建立原始行号映射；不能按行数碰巧相同就复用。未指定 ID 时，row_id 是原始 CSV 的 0 起始行号，不含表头。

**方式 B：原索引不可恢复。** 只有在有明确组标识、时间或研究目的时才选相应生成规则。同一数据集，两项目互相复制同一 prepared 目录即可。以下为示例命令，替换本地表头值：

```bash
python data_io.py prepare --csv data/raw/traffic.csv --label traffic_class --normal-label Normal --features-file examples/xiiotid_numeric_fields.txt --split-mode time --time-column capture_time --group-column session_id --out data/time_split
```

- `time`：按不重叠的全局时间窗口划分，目标为训练/验证/测试 60%/16%/24%；相同时间点不跨边界。若传入会话列，整组剔除跨界会话。如时间列只含时分秒、另有日期，先拼接为完整 ISO 时间，再准备数据；不要把每天同一时刻视为同一时间。
- `group`：按会话或采集批次整体随机划分，需 `--group-column`；约 60%/16%/24% 按组数分配，实际行数与类别分布在数据卡中查看。
- `stratified`：按行分层随机划分（相同比例）；适合离线演示或关于同分布问题的对比，不声称时序泛化或会话隔离。指定组标识时不允许此模式。

对于外部索引，项目保持原有比例。缺失某个测试类别时，查看样本量，避免声称评估了该类别；验证/测试若有训练期完全未出现的类别，当前闭集方案会报错，不会自动删类。若重复连接不能通过会话或稳定标识核查，明确说明此限制或重建划分。

## 3. 哪些数据能在什么时候被谁读取

- `data_io.py` 是离线基准构造器。它产生真实标签参考、划分和整个数据卡，便于实验室内部数据管理员核查。
- 训练样本的**数值特征**（有标注和未标注均可）用于拟合缺失值中位数、IQR，训练中常数或全缺失列剔除。验证/测试仅应用训练变换。数值按 (x − median)/IQR 缩放，IQR≈0 取 1，再裁剪到 [−8,8]。数值清洗是示例默认设置，两组共享。
- 半监督掩码生成器作为离线评测组件可利用训练和验证真值构造受控预算。训练器只接收所选人工标签和未标特征；未抽中的原验证样本不参与建球。隐藏训练标签只在方法冻结后由审计组件读取；测试标签只用于评价。不要将整份标签向量或 manifest 中的完整类别计数送入损失、阈值选择或模型状态更新。
- 输出：`bundle.npz` 包含 float32 特征矩阵 `X_{train,val,test}`、int64 标签 `y_{train,val,test}` 及稳定字符串 ID `{train,val,test}_ids`；`manifest.json` 包含原始 CSV SHA-256、外部分割文件 SHA-256、训练变换、类别映射（normal=0）、各集合样本量、顺序敏感的角色 ID 摘要、编码后跨集合向量重合比例与 bundle 摘要；`splits.csv` 是本次实际行分配。相同特征向量不是相同会话的充分证据，需结合实际会话标识检查。`load_bundle()` 默认复核数据包 SHA-256 以防误混文件。

## 4. 新 CSV 推理（不重新拟合）

```python
from data_io import transform_unlabeled_csv
X_new, row_ids = transform_unlabeled_csv("data/real", "data/new_flows.csv", id_column="record_id")
```

新 CSV 只需要训练时保留的原始字段和可选 ID，不需要目标标签，也不依赖数据划分。变换读取原始训练的中位数、IQR、训练类别词表及特征顺序。实际预测需使用与该数据包配套的检测器和选中字段清单。
