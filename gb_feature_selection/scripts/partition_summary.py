from pathlib import Path
import pandas as pd
P=Path('verified/partition_lpuTcdSu')
def load(n):return pd.read_csv(P/'report'/(n+'.csv'))
a=load('summary');q=load('geometry_cost')
methods=['GB','Global','Random','KMeans','CART','Local','LocalMatch']
z=a[a.method.isin(methods)]
def table(df):
    def row(v):return '| '+' | '.join(str(x) if isinstance(x,str) else ('—' if pd.isna(x) else f'{x:.3f}' if isinstance(x,float) else str(x)) for x in v)+' |'
    return '\n'.join([row(df.columns),row(['---']*len(df.columns))]+[row(r) for r in df.itertuples(index=False,name=None)])
def wide(x,val,cols=methods):
    return table(x.pivot(index=['dataset','task','k'],columns='method',values=val)[cols].reset_index())
msg="""# 粒球是否不可替代？两套完整数据的配对实验

**结论**　局部结构对多分类有用，但当前二均值与 BIC 组合没有显示出普遍不可替代性。特别值得保留的结果是 X 五字段下的少数类表现与字段稳定性，以及 Edge 五字段相对全局和无结构分区的提升。粒球数匹配后，其他有结构的方法常能复现甚至超过上述总体分类性能。

[交互诊断页](report/explore.html) · [方法、复杂度和审计](protocol.md) · [主表](report/summary.csv) · [逐种子](report/seeds.csv) · [逐类](report/classes.csv) · [匹配前后的敏感性](report/sensitivity.csv)

## 1　固定信息贡献后，分区结构改变了什么

B、M 分别只用各自任务的训练标签独立选列；指标为五次分组留出的测试 Macro-F1 百分数。每个预算都对应完整前向路径的相应前缀。GB 每轮在已选空间中重建。Global、Local 分别为单区和仅沿用局部试分的消融。Random、KMeans、CART、LocalMatch 与 GB 逐轮匹配分区数和最小支持阈值。替代方法获得 GB 的训练容量日程，因此这里检验给定容量时的成员划分，不能推出 BIC 的容量决策本身没有贡献。

"""+wide(z,'F1')+"""

按各数据集与预算均值计，GB 多分类在 10 个组合中都高于 Global、Random。与 CART 比为 2 胜 5 平 3 负，与 KMeans 比为 3 胜 4 平 3 负。二分类对 Global 为 5 胜 5 负，对 CART 为 2 胜 4 平 4 负。比较是在相同预算下进行，各组合样本有重叠，不能把次数当独立显著性检验。

Edge M 五字段 GB 相对 Global 提升 27.58 个百分点，相对 Local 提升 12.57 个百分点。把局部细分调整到匹配容量后，差距归零。KMeans、CART、LocalMatch 与 GB 在同一个种子内选择的无序字段集合五次都相同。不能把原先相对 Local 的收益全部归给从根重建或球形几何。Edge B 在 60 次重建中有 12 次回到单区，分布于四个种子。这几轮的下一步无法检验不同成员结构，末步回到单区则不影响既有选择。

## 2　五字段的逐任务对比

sd 为五次样本标准差，J 为十对字段集合的 Jaccard 均值，GB_wins、ties 表示 GB 相对该方法的逐种子胜场和平局数。B 另列攻击召回和正常误报率，M 的 rare_F1、rare_R 按训练集最少三种攻击计算。

"""+table(z[(z.k==5)&(z.task=='B')][['dataset','method','F1','sd','attack_R','FPR','J','GB_wins','ties']])+"""

"""+table(z[(z.k==5)&(z.task=='M')][['dataset','method','F1','sd','rare_F1','rare_R','J','GB_wins','ties']])+"""

X M 五字段 CART 总体略高于 GB，GB 的少数类 F1 高约 1.55 个百分点。GB 相对 KMeans 的少数类 F1 提高约 6.76 个百分点，其中 MitM 的 F1 从 56.70% 提至 75.43%。相对全局评分，GB 提高了 MitM、crypto-ransomware，但 Fake_notification 下降。这支持按类分析局部条件，不宜宣称所有少数类都受益。

## 3　少数类与稳定性随预算变化

### M 少数类 Macro-F1

"""+wide(z[z.task=='M'],'rare_F1')+"""

X 八字段的自然细分达到 89.80%，高于 GB 的 84.95%。十二字段 CART 达到 93.60%，GB 为 90.65%。五字段优势随预算变化。Edge 五字段后整体和少数类得分均没有随维度单调增加。

### 字段集合 Jaccard

"""+wide(z,'J')+"""

稳定性只表明跨种子一致，Random 也可能稳定地选择相同字段，需结合性能解读。完整顺序的秩相关、共同前缀和逐字段频次见 [summary](report/summary.csv) 与 [frequency](report/frequency.csv)。

## 4　固定前四字段，直接考察第五步

下表先在完全相同的四字段空间计算分区，再选第五字段。same 是与 GB 第五字段相同的比例。radius、overlap、purity 分别为按支持度加权的平均半径、与异类多数标签区域存在平均半径重叠的质量份额、训练纯度。只有单个多数标签时重叠未定义。几何量只诊断，不参与评分。

"""+table(load('context').groupby(['dataset','task','method'])[['balls','same','radius','overlap','purity','F1','rare_F1']].mean().reset_index())+"""

Edge M 的 GB、CART、KMeans 都在 5/5 次选择相同第五字段，尽管训练纯度、半径与重叠不同。X M 上，GB 与 CART 在 4/5 次选同一字段，几何重叠份额约为 7.8% 与 53.8%，测试 Macro-F1 却为 87.88% 与 87.93%。更小的平均半径或更低的重叠没有直接转化为更高的分类成绩。这里使用分箱空间，名义类别编号带有人为顺序，平均距离也不等于严格覆盖半径。完整诊断包含球中心、半径和类别直方图。

## 5　代价与剪枝

选列墙钟秒数，含该轮最终重建，不含诊断、公共编码及 RF。共享主机的批次耗时会随负载变化。替代分区方法的计时不含获取参照容量日程的代价，故只比较给定日程下的执行成本。

"""+wide(q,'seconds',methods+['Active'])+"""

GB 在 Edge、X 五字段 M 分别用约 1.20、15.48 秒，LocalMatch 为 0.21、2.08 秒。X 十二字段 M 重建约 52.25 秒，占 GB 选列 59.66 秒的大部分。GB 完整十二步 M 的进程峰值 RSS 约为 Edge 232 MiB、X 657 MiB。详见 [逐轮统计](report/steps.csv)、[计时与内存](report/geometry_cost.csv)。

Active 跳过纯球与不足 64 行的父球。20 条路径 240 轮均复现 GB 的候选贡献、选列和各区类别计数。以下是在完全相同分区内交替计时的候选评分加速比，按五个种子取中位数，大于 1 表示更快。

### 按行剪枝

"""+table(load('benchmark').groupby(['dataset','task','k']).speedup.median().unstack().reset_index())+"""

### 偏移缓存与直方图块剪枝

"""+table(load('block_benchmark').groupby(['dataset','task','k']).speedup.median().unstack().reset_index())+"""

按行剪枝在 43/100 组更快，中位比 0.975。缓存后的块剪枝在 53/100 组更快，中位比 1.008。没有稳定端到端加速证据。下一步更有价值的方向是保持原始计数权重的重复向量压缩，或仅在边界变化时局部修复，并对照全量重建逐步核验得分与路由。尚未运行这些新变体。

## 6　核验结果

主路径 160 条，补严格容量路径 8 条。最终所有匹配方法的 240 个逐轮计数分别与 GB 完全一致，最小支持均不少于 32，随机对照还匹配每个分区的大小。额外固定前缀的 60 个等容量对照也全部通过。强制容量修复只改变 3 个已报告预算的端到端字段组合，均为 Edge 十二字段 LocalMatch。二分类种子 123 改变 +3.26 个百分点，多分类种子 42 和 123 分别改变 −0.11 与 −0.56。五字段结论不依赖同值拆分。

共 800 条主路径方法结果及 80 条固定前缀替代结果。包含敏感性核验在内，共有 400 个唯一评估记录，210 个新增拟合、190 个复用。3 个仅用于匹配前敏感性检查。所有新拟合验证锁、类别测试支持度、分组划分、GB 参照结果均复核。对同一测试划分的重复探索不提供独立的外部泛化证据。
"""
(P/'README.md').write_text(msg.replace('；','。'),encoding='utf8')
