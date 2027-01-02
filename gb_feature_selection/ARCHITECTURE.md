# 项目目录与依赖

从仓库根目录运行 `bash gb_feature_selection/scripts/run_a100.sh`。主实验的五个种子、样本范围、训练集拟合和验证集选参规则见[实验协议](docs/holdout.md)。

## 按任务找代码

| 任务 | 维护位置 | 说明 |
| --- | --- | --- |
| 数据准备 | [gbfs/data_io.py](gbfs/data_io.py) | 读取、转换与校验数据包。原 data_io.py 保留命令行和公开导入 |
| 主实验 | [gbfs/holdout](gbfs/holdout/) | cohort 读取全量数据并构建分组，registry 划分并核验，ranking 编码和排名，evaluation 选参与评估 |
| 粒球与信息计算 | [gbfs](gbfs/) | balls、information、selector 和 semantic 供不同流程使用 |
| 离线分析 | [reports](reports/) | 同一主题的统计、表格、绘图和交互模板放在一起 |
| 历史复算 | [reproduction](reproduction/) | 按原始清单校验源码，在独立目录恢复历史路径 |
| 启动及历史研究 | [scripts](scripts/) | 保留服务器入口、已锁定的研究脚本和旧命令适配 |
| 数据检查 | [tools/xiiotid](../tools/xiiotid/) | overview、missing_values、time_coverage、class_distributions 依次对应旧版四个编号脚本 |
| 回归检查 | [tests](tests/) | 主实验导入隔离、五种子划分、编码、计数库、报告与冻结清单 |

依赖方向为启动器 → 主实验 → 核心算法与数据读取。主实验仍使用 runs/full3 的 card、g、y 作为源数据校验和分组约束，不读历史折号。报告从导出文件读取数据。历史源码按原始哈希校验，禁止把当前代码的哈希写回历史清单。

## 命名与迁移

新增 Python 文件用小写下划线命名。先选职责目录，再用研究主题和用途命名。只负责启动的命令放在 scripts。共享算法放入 gbfs，离线统计放入 reports。实验编号保留在归档、论文和对照表中。

| 旧模块前缀 | 现用模块前缀 | 研究主题 |
| --- | --- | --- |
| scripts.p1_ | reports.sample_size_ | 训练规模 |
| scripts.p2_ | reports.crossfit_ | 分组交叉拟合 |
| scripts.c1_ | reports.candidate_ablation_ | 候选消融 |
| scripts.g1_ | reports.ball_generation_ | 粒球生成 |

上表只适用于已迁移的报告、表格、图形、页面及其分析代码。训练和独立校验仍保留原名。例如在本目录执行 `python -B -m reports.crossfit_view <含汇总表的工作目录>`。生成命令会写入工作目录，复核时先在空目录放入所需输入。留出结果报告使用 `python -B -m reports.holdout_report <结果目录>`。

## 验证

在本目录运行以下命令。原生计数测试需要 IFFS_OUT 指向含 counts.so 的临时目录，未提供时按测试提示跳过。完整 G1 复算额外需要已有派生输入、Matplotlib、中文字体和 Chrome。

```sh
python -B -m unittest discover -s tests
python -B scripts/check_contributions.py
python -B -m scripts.g1_rebuild --all
python -B -m scripts.g1_rebuild --replay
```

[历史源码处理](../docs/adr/0001-frozen-sources.md) · [领域术语](../GLOSSARY.md)
