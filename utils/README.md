# utils · 粒球参考实现库

来源：GitHub 账号 [`syxiaa`](https://github.com/syxiaa)（夏书银，粒球计算 GBC 的主要提出者）。
拉取日期：2026-12-10。用途：课题一《基于粒球局部条件增益的工业互联网入侵检测特征选择》的**参考实现**，不参与本项目主流程，不作为被测方法。

## 1. 拉取方式与完整性

- 本机 `github.com` 的 HTTPS CONNECT 被代理拦截，`git clone` 不可用；改用 `codeload.github.com` 的**分支归档 ZIP**下载后解包。
- 因此各目录**不含 `.git` 历史**，只有该分支最新快照。需要提交历史或 Issue 时请在有网络的机器上另行 `git clone`。
- 仓库内以 `.rar` / `.zip` 封装的子项目已就地解包（原归档保留，便于核对）。仅以下**纯数据**归档未解包，避免重复占用空间：

  | 归档 | 内容 | 大小 |
  |---|---|---|
  | `GBSampling/dataset16.zip` | `dataset16.mat` | 11 MB |
  | `ball-k-means/data+centers(1).zip` | 高维聚类测试 CSV | 25 MB |
  | `SLR/data.rar` | UCI CSV | 1.2 MB |

- `WSMOTE` 仓库为**空仓库**（无任何提交），未纳入。
- 合计 29 个仓库、约 185 MB。

## 2. 与课题的相关性分级

### A 级 — 直接相关：粒球 + 特征选择 / 属性约简

| 目录 | 关键文件 | 说明 |
|---|---|---|
| `GBFS` | `gen_ball.py`、`pso.py`、`GBFSVM_fourclass.py` | 实为**粒球 SVM 分类器**（`demo_func` 是 GBSVM 对偶目标 `½‖w‖²−Σx`，PSO 只作该二次规划的求解器），**不是特征选择**。可借鉴的是 `gen_ball.py` 的建球与 `del_ball` 剔除机制 |
| `GBC` | `gb_origin.py`、`gb_accelerate_upload.py`、`gb_adaptive_upload.py`、`gb_knn.py` | 《An Efficient and Adaptive Granular Ball Generation Method in Classification Problem》官方代码，含原始/加速/自适应三种建球方式与分裂过程可视化 |
| `GBNRS` | `GBNRS_new/xin_de.py` | 粒球邻域粗糙集属性约简（对应文献 GBNRS） |
| `GBRS` | `GBRS/Code/GBRS.py`、`GBRS-GBRCT/`、`对比试验（谢师姐）/` | 粒球粗糙集统一模型（Pawlak 粗糙集 + 邻域粗糙集），附带 `DataSet/` 下 20 余个 UCI 数据集，可直接复用做对比实验 |

### B 级 — 粒球的其他任务：可借鉴建球与评价机制

| 目录 | 关键文件 | 说明 |
|---|---|---|
| `GBSampling` | `GBSample/GranularBall.py`、`GBS_Imbalanced.py`、`GBS_Range.py` | 粒球采样与不平衡分类（基于粒度球边界） |
| `GBS` | `GranularBall.py`、`GBS.py`、`GBS_Imbalanced.py`、`GBS_Range.py` | 粒球采样早期版本，与 `GBSampling` 同源 |
| `GBCloud` | `GranularBall.py`、`GranularCloud.py`、`CloudDistribution.py`、`NormalDistribution.py` | 粒球 + 云模型（Granular Cloud） |
| `GBSVM-linear-and-nonlinear-` | `GBSVM.py`、`nolinear-GBSVM/`、`tolls/gen_ball.py` | 粒球支持向量机；README 讨论核空间中建球的问题 |
| `Comparative-experiment-of-GBSVM-SVM-PSOGBSVM-RDGBSVM-` | `RD/`、`SVM-w-SMO-master/` | GBSVM / SVM / PSOGBSVM / RDGBSVM 对比实验 |
| `ball-k-means` | `C++Version/`、`PythonVersion/` | 粒球 k-means（C++ 39 stars） |
| `CFk-means` | `ball-ann.cpp`、`ball-exp.cpp`、`ball-hamerly.cpp` | 粒球 k-means 的 C++ 加速变体 |
| `GRRS` | `GRRS.py`、`GRRSCTree.py`、`SDNRS.py` | 粒度粗糙集属性约简，含递归阈值投票式约简 |

### C 级 — 粗糙集 / 邻域 / 采样 / 标签噪声背景

| 目录 | 主题 |
|---|---|
| `FNCF-FAR`、`FNCF_FAR` | 快速邻域计算及其在邻域粗糙集中的应用 |
| `powerroughset` | MATLAB 特征选择基线集（Cfs / Fisher / Laplacian / Lasso 等） |
| `SLR` | 稀疏学习粗糙集（C_SLR、FAR_SLR），Python 实现 |
| `RSLRS`、`SNR`、`RSDS`、`RSMOTE`、`Icorss-validation` | 重采样 / 不平衡分类 / SMOTE 变体 |
| `NSF`、`RPD-NFL`、`RPD`、`CRF-NFL`、`Multiclass-Label-Noise-Filtering-Learning`、`Adaboost_selffiltering` | 标签噪声过滤、相对概率密度、完全随机森林 |
| `HIEA` | MATLAB 进化算法（GA / ABC / DE / FA）实现，与本课题无直接关系 |

### D 级 — 与本课题无关

| 目录 | 说明 |
|---|---|
| `WebServer` | fork 自 `linyacool/WebServer` 的 C++ 高性能 Web 服务器，纯属账号下的无关仓库 |

## 3. 使用建议

1. **先读 `GBC/gb_origin.py`**：它是最朴素的粒球定义（中心=均值、纯度=多数类占比、按 k-means 或类中心分裂），与课题文档 4.2 节的公式一一对应，适合用来核对自研实现的建球语义。
2. **再读 `GBRS/GBRS/Code/GBRS.py`**：它的 `overlap_resolve` 会反复以球心为初始中心重聚类直到球数稳定，用于消除异类球重叠——正好对应本课题 `trajectory.csv` 里长期为 1.0 的 `mixed_fraction`。
3. **`GBRS/DataSet/`** 是现成的小规模基准数据，可用于快速验证建球与增益计算的正确性，不必先接入工业流量数据。
4. 这些实现大多面向 UCI 静态表格数据、默认全量载入内存，**不适合直接用于 X-IIoTID 量级**（80 万条）的流量数据，仅作语义参考。

## 4. 许可与引用提醒

- 各仓库许可状态不一（部分无 LICENSE 文件），**复制代码进论文/产品前必须逐个确认授权**。
- 引用请以作者原论文为准，不要以本目录的代码快照作为学术出处。
- 本目录为只读参考，课题主流程（`gb_feature_selection/`）**不 import 这里的任何模块**，避免隐式耦合与版本漂移。
