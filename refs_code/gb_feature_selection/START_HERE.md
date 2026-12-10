# 从这里开始 · 工业流量特征选择

用粒球局部条件互信息逐轮选字段，在相同字段数下，用同一个随机森林比较各方法。 本工程内含独立代码、配置、测试和验证结果。**先把整个 ZIP 解压到普通目录，再打开终端进入与本文件同级的目录。** 不需要另一个项目，也不需要先申请数据。

## 1. 第一次运行

推荐 Python 3.12。Windows PowerShell 不需要激活环境：
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_demo.py
```

Linux / macOS：
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_demo.py
```


安装依赖后，默认运行不下载数据、不调用在线服务，CPU 即可。每次自动生成新的 `outputs/<运行编号>/`；也可用 `--workspace outputs/first_run` 指定一个全新目录。遇到错误请打开对应阶段的 `.log`。可以在安装前直接双击包内的 `verified/synthetic/report.html` 和 `verified/xiiotid/report.html`，查看本版本的实际运行样例。

## 2. 检查输出

打开此次生成的 `report.html`，图和表均直接嵌入，Chrome 等浏览器可离线查看。`pipeline.json` 记录了步骤、命令、时间与退出码；`results/` 里保存：fields.csv（入选顺序）、trajectory.csv（粒球纯度与得分）、local_counts.csv（训练／验证的计数）、result.csv（验证／测试指标）和 models/（随机森林）。测试命令：
```bash
python -m unittest discover -s tests -v
```

## 3. 切换到真实数据

**先验证公开 CSV 接入。** 从[数据作者页面](https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset)取得原始 ZIP 或解压后的 CSV。脚本从 `class1` 的 Normal、BruteForce、Generic_scanning、RDOS 各抽取最多 600 条，只读取流量数值字段，不使用 IP、时间戳、OSSEC 告警等字段。
```bash
python scripts/xiiotid_smoke.py --archive /path/to/XIIoTID.zip --out data/xiiotid_check
python run_demo.py --prepared-data data/xiiotid_check/bundle --workspace outputs/xiiotid_check --evaluate
```
这个四类等量子集只验证流程。按原始特征完全一致的样本组划分，组不是会话，稳健变换后的相同向量比例见数据清单；不得据此推断原始频率或跨时段泛化。源文件的 SHA-256、样本量和复现设置见 `verified/xiiotid/source_recipe.json`。

**再开展课题实验。** 按 `docs/DATA.md` 使用已有 CSV、可信标签和训练／验证／测试索引生成正式数据包。读取 `README.md` 里分阶段的训练、评估和对新 CSV 的预测命令。`run_demo.py --prepared-data ...` 默认止于训练；只有加 `--evaluate` 才做独立测试。不要在用测试结果调整配置后继续把同一测试集称为独立评估。

## 4. 组内接手

研究生如已确认 FSNID 原定义兼容多分类，先按 README 导出各训练子样本的 ID，再导入该次真实选择的字段。若没有这些产物，demo 使用固定预算 5，不显示 FSNID 的成绩。合成机制检验与多预算曲线的入口分别为 `python -m gbfs mechanism --help`、`python -m gbfs grid --help`。


| 位置 | 负责的内容 |
|---|---|
| `data_io.py`、`docs/DATA.md` | 索引验证、只用训练数据拟合预处理、指纹、无标签 CSV 变换 |
| `gbfs/` | 项目的建球、学习／评分、实验和命令行模块 |
| `configs/` | 快速演示参数与正式研究参数 |
| `scripts/` | 离线报告、真实数据小样本验证 |
| `tests/` | 数据隔离和方法行为的回归测试 |
| `verified/` | 发布前实际运行的图表和汇总；不含第三方原始数据及虚拟环境 |

把本项目放入团队自己的 Git 仓库，提交修改后的代码和配置。原始数据、机器相关路径、模型与日常训练输出不要提交。默认依赖为跨平台范围；`requirements-tested.txt` 提供本次 CPU 验证使用的版本。
