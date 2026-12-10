# 停止规则修正与复验（2026-12-11）

## 修的是什么

`purity_limit=0.93` 是**绝对纯度阈值**：节点纯度达到 0.93 才停止分裂。C 类问题上它容忍的不纯度恒为 `1 - purity_limit`，与 C 无关，所以在二分类上标定的 0.93 在 4 类 / 19 类问题上几乎不触发。

后果不是"树长得深一点"，而是**监督项等于不存在**：

| 数据 | 种子 | gb_purity vs gb_geometry 入选字段 | Macro-F1 差值 |
|---|---|---|---|
| synthetic | 10 | 9 个种子逐位相同 | 9 个恰好 0，1 个 −0.0155 |
| xiiotid | 2 | 2 个种子逐位相同 | 2 个恰好 0 |

也就是说，旧记录里 `gb_purity = gb_geometry = 0.8699 / 0.6925` 不是巧合，而是这一缺陷的直接读数。

## 改成什么

新增 `purity_mode`：

- `absolute`：原规则，保留用于复现旧结果。
- `gain`（默认）：分裂带来的纯度提升 `max(p_L, p_R) − p_0` 小于 `1 − purity_limit` 才停。提升量是两个纯度之差，与 C 无关，任何类别数下都有工作区间。

叶球按原因分列计数（`supervised_stops / size_stops / depth_stops / nosplit_stops / no_features`，之和等于叶球数）。`supervised_stops = 0` 即监督项失效，`trajectory.csv` 可直接查。

同一快速配置（64 棵树、`min_leaf=32`、k=5）下的粒度变化：

| 数据 | 规则 | 叶球总数（10 种子累加） | supervised_stops |
|---|---|---:|---:|
| synthetic | absolute | 685 | 96 |
| synthetic | gain | 298 | 146 |
| xiiotid | absolute | 50 | 11 |
| xiiotid | gain | 48 | 2 |

## 复验结果（synthetic，10 种子，64 棵树，k=5）

| 方法 | absolute | gain |
|---|---:|---:|
| all_features（18 字段） | 0.8757 | 0.8757 |
| gb_equal_m | 0.8697 | 0.8711 |
| **gb_purity** | **0.8653** | **0.8689** |
| cmim | 0.8669 | 0.8669 |
| gb_geometry | 0.8668 | 0.8668 |
| gb_no_redundancy | 0.8632 | 0.8597 |
| global_mi | 0.7318 | 0.7318 |

配对差（`gb_purity` 减对照，10 种子）：

| 对照 | absolute 均值 | gain 均值 | gain 中位数 | gain Wilcoxon p |
|---|---:|---:|---:|---:|
| gb_geometry | −0.0016 | +0.0021 | +0.0013 | 0.219 |
| gb_no_redundancy | +0.0021 | +0.0092 | +0.0071 | 0.055 |
| cmim | −0.0014 | +0.0010 | +0.0010 | 0.275 |
| all_features | −0.0083 | −0.0061 | — | — |

两个附带读数：冗余校正项只有在球由标签驱动之后才开始产生价值（+0.0021 → +0.0092）；`n_leaves` 下降 63% 同时让剩余类别熵的估计更稳，代价是局部性变弱。

## 结论边界

修正解决了**可操作性**，没有解决**有效性**：

1. 效应量 +0.0021，种子间标准差 0.0056。n=10 的最小可检测效应为 0.0049，80% 功效需约 56 个配对种子。
2. 该 fixture 上 18 字段的 all_features 比任何 5 字段方法高 0.6–0.8 个百分点——预算在这里只是减分项，不是资源约束。
3. 方法要利用的三类结构（字段冗余、标签捷径、会话泄漏）在合成数据里都不存在；xiiotid fixture 的 16 字段本身已是人工挑选的子集。

唯一站得住的机制证据是构造性检验（`mechanism_*.csv`）：在真值已知的 oracle fixture 上，本方法 10/10 找回仅通过交互项有效的字段，CMIM 为 1/10，且两种停止规则下都是 10/10——说明修正没有破坏核心机制。

## 环境

python 3.13.14、numpy 2.5.5、pandas 3.1.2、scipy 1.18.1、scikit-learn 1.10.0。与 `verification.json` 里旧的 3.12.16 记录不同，树模型在同一 `random_state` 下的具体取值可能有微小差异，跨环境的绝对数值不可直接比较，同环境内的对照可比较。

## 复现

```bash
python data_io.py demo --out data/demo
python scripts/purity_ablation.py --data data/demo --config configs/demo.json --out runs/purity_ablation
python -m gbfs mechanism --out runs/mechanism --seeds 10 --purity-mode gain
```
