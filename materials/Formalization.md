# 课题一 形式化

> 单一文档：数据 → 目标 → 通用框架 → 局部条件增益 → 方法 → 与五篇的关系 → 工程约束。
> 记号对齐 Xia et al., *Granular-Ball Computing: An Efficient, Robust, and Interpretable Adaptive Multi-granularity Representation and Computation Method*, 2026：样本集 \(X\)、粒球集 \(GB=\{GB_1,\dots,GB_m\}\)、\(GB_i=(X_i,c_i,r_i)\)。候选字段记为 \(a\)，以避开综述中 \(X\) 表示数据的用法。全文只保留必要符号，不引入逐子集的函数族。
> 课题 PDF 原文没有显式公式；本文的公式是对其文字描述的一致形式化。

---

## 0. 记号

| 符号 | 含义 |
|---|---|
| \(X=\{x_1,\dots,x_n\}\) | 样本集，\(x_i\) 为一条连接/会话记录 |
| \(A=\{a_1,\dots,a_d\}\) | 字段集 |
| \(Y\in\{0,1,\dots,C\}\) | 类别，0 为正常，\(1,\dots,C\) 为攻击类型 |
| \(s_i\) | 会话 ID |
| \(S\subseteq A,\ \lvert S\rvert\le B\) | 已选字段与预算 |
| \(x_S\) | \(x\) 在 \(S\) 上的投影 |
| \(f^{(S)}_{\theta}\) | 只用 \(S\) 训练的检测器 |
| \(\mathcal{D}_{\mathrm{tr}},\mathcal{D}_{\mathrm{va}},\mathcal{D}_{\mathrm{te}}\) | 训练/验证/测试集 |
| \(GB(S)=\{GB_1,\dots,GB_m\}\) | 由 \(S\) 生成的粒球集 |
| \(GB_i=(X_i,c_i,r_i)\) | 第 \(i\) 个球：样本集、中心、半径 |
| \(n_i=\lvert X_i\rvert\) | 球内样本数 |
| \(\pi_i\) | 球纯度（球内多数类占比） |
| \(T,\ n_{\min}\) | 纯度阈值、最小球样本数 |
| \(H_i(Y)\) | 球内类别熵 |
| \(G(a\mid S)\) | 局部条件增益 |
| \(R(a\mid S)\) | 冗余校正后的排序分数 |

与综述的差别只有两处：本项目的球由**已选字段子集**生成，故写作 \(GB(S)\)；球的生成受**监督**（纯度引导）。其余记号一致。

---

## 1. 数据

### 1.1 记录与标签

\[
X=\{(x_i,y_i,s_i)\}_{i=1}^{n},
\qquad
x_i=(x_i^{\mathrm{cont}},x_i^{\mathrm{cat}}),
\qquad
y_i\in\{0,1,\dots,C\}.
\]

\(x_i^{\mathrm{cont}}\) 是连续字段（时长、包数、字节数、包间隔统计量等），\(x_i^{\mathrm{cat}}\) 是离散字段（协议类型、TCP 标志、端口类别等）。二分类复现时取 \(\tilde{y}_i=\mathbf{1}[y_i\neq0]\)。

### 1.2 编码与投影

类别字段在训练集上拟合编码 \(\phi\)，得数值向量

\[
x_i=\left[x_i^{\mathrm{cont}},\ \phi(x_i^{\mathrm{cat}})\right]\in\mathbb{R}^{d},
\qquad
\mathbf{X}\in\mathbb{R}^{n\times d}.
\]

字段子集 \(S\) 的投影为 \(x_{i,S}=(x_{ij})_{j\in S}\)，矩阵记为 \(\mathbf{X}_S\in\mathbb{R}^{n\times\lvert S\rvert}\)。

> 编码、缺失值填充、标准化都只在训练集上拟合，再应用到验证/测试集，避免信息泄漏。

### 1.3 会话级划分

\[
X=X_{\mathrm{tr}}\cup X_{\mathrm{va}}\cup X_{\mathrm{te}},
\qquad
\mathcal{S}(X_{\mathrm{tr}})\cap\mathcal{S}(X_{\mathrm{va}})
=\mathcal{S}(X_{\mathrm{tr}})\cap\mathcal{S}(X_{\mathrm{te}})
=\mathcal{S}(X_{\mathrm{va}})\cap\mathcal{S}(X_{\mathrm{te}})
=\emptyset,
\]

其中 \(\mathcal{S}(\cdot)\) 表示该集合中出现的会话 ID 集合。原因是工业流量中同一会话的多条记录高度相关，按样本随机划分会造成**会话泄漏**，使测试性能虚高。

### 1.4 数据集与预算

\[
X^{\mathrm{main}}=\text{X-IIoTID},
\qquad
X^{\mathrm{rep}}=\text{Edge-IIoTset}.
\]

两者是**独立实验**，不是跨数据集迁移：在 \(X^{\mathrm{main}}\) 上完成主比较，在 \(X^{\mathrm{rep}}\) 上重复同一流程检验稳定性。若 FSNID 复现数据的划分索引可追溯且无跨集合会话泄漏，则优先沿用该划分。

预算按课题 PDF 取

\[
B=
\begin{cases}
\lvert S_{\mathrm{FSNID}}\rvert, & \text{若 FSNID 原评分可用于多分类},\\
5, & \text{若必须修改 FSNID 原算法}.
\end{cases}
\]

所有对比方法输出同样大小的 \(S\)，用同一分类器评估。

---

## 2. 问题

### 2.1 双层优化

\[
S^{*}=\arg\max_{\substack{S\subseteq A\\ \lvert S\rvert\le B}}\ \mathrm{MacroF1}\left(f^{(S)}_{\theta^{*}(S)};\mathcal{D}_{\mathrm{va}}\right),
\]

内层为

\[
\theta^{*}(S)=\arg\min_{\theta}\ \frac{1}{\lvert\mathcal{D}_{\mathrm{tr}}\rvert}\sum_{(x,y)\in\mathcal{D}_{\mathrm{tr}}}L\left(f^{(S)}_{\theta}(x_S),y\right).
\]

外层是 \(\binom{d}{B}\) 规模的离散组合搜索，内层每次都要重训分类器。取 \(d=80,B=5\)，外层状态数约 \(2.4\times10^{7}\)，不可直接求解，必须用过滤式代理。

分类损失取交叉熵 \(L_{\mathrm{CE}}(f,y)=-\log f_y\)，其中 \(f^{(S)}_\theta(x_S)\in[0,1]^{C+1}\) 是各类别预测概率。

### 2.2 等价的风险形式

外层也可写成期望风险最小化：

\[
S^{*}=\arg\min_{\substack{S\subseteq A\\ \lvert S\rvert\le B}}\ \mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{va}}}\left[L_{\mathrm{CE}}\left(f^{(S)}_{\theta^{*}(S)}(x_S),y\right)\right].
\]

这与 Macro-F1 最大化方向一致，但 Macro-F1 对类别不均衡更稳健，故以它为主指标。

### 2.3 Macro-F1 与报告指标

\[
\mathrm{MacroF1}=\frac{1}{C+1}\sum_{c=0}^{C}\frac{2P_cR_c}{P_c+R_c}.
\]

另报告：各类召回率；样本最少的三个攻击类的平均召回率；合并为正常/攻击后的攻击召回率与正常误报率。

---

## 3. 通用框架

五篇方法共享同一条四步流程：

\[
S\ \longrightarrow\ GB(S)\ \longrightarrow\ \{\phi(GB_i)\}_{i=1}^{m}\ \longrightarrow\ \mathcal{E}(S)\ \longrightarrow\ S',
\]

即先按 \(S\) 粒化，给每个球一个局部量 \(\phi\)，聚合成子集评分 \(\mathcal{E}\)，再由搜索策略选出新子集。形式化为

\[
\mathcal{E}(S)=\Phi\bigl(\phi(GB_1),\dots,\phi(GB_m)\bigr).
\]

五篇的差异只在 \((\phi,\Phi)\) 的取法，不在流程。注意这里只有**一个**评价量 \(\phi\)，它对所有 \(S\) 通用，不需要为每个子集单独定义一族函数。

---

## 4. 五篇的局部量

| 方法 | \(\phi(GB_i)\) | \(\Phi\) | 选择 |
|---|---|---|---|
| SFS-GBC | 纯度 \(\pi_i\)、紧致度 \(C_i\) | ICC/ICD 加权 | 前向，\(J_{S\cup a}-\lambda J_S\) |
| GBDH-FS | 超边权重 \(w_E\) | 模函数覆盖 | 边际增益 + IR/RP 剪枝 |
| GBCFS | 正域成员 | 正域 \(GPos\) | 约简 |
| 模糊优势粒球 | 优势度、邻域熵 | 熵聚合 | 约简 |
| Ze-MGM | 多粒度 zentropy | 递归聚合 | 约简 |
| **本项目** | \(H_i(Y)-H_i(Y\mid a)\) | 按 \(n_i/n\) 加权 | 固定预算贪心 |

其中 SFS-GBC 的紧致度为

\[
C_i=\frac{1}{n_i}\sum_{x\in X_i}\max\left(0,\;1-\frac{\lVert x_S-c_i\rVert}{r_i}\right).
\]

这张表暴露一个共同点：**\(\phi\) 只依赖 \((S,GB_i)\)，不含候选字段**。\(\phi(GB_i)\) 回答的是“这个球有多纯、多紧、多可分辨”，而不是“再加一个字段还能多得到什么”。这是后文全部论证的起点。

---

## 5. 局部条件增益

### 5.1 定义

\[
G(a\mid S)=\sum_{i=1}^{m}\frac{n_i}{n}\left[H_i(Y)-H_i(Y\mid a)\right],
\]

其中 \(H_i(Y)\) 是球内类别熵，\(H_i(Y\mid a)\) 是球内按 \(a\) 取值分组后的条件熵。

### 5.2 定理 1

\[
G(a\mid S)=I\left(a;Y\mid GB(S)\right).
\]

**证明**：由条件互信息的链式法则，\(I(a;Y\mid GB)=H(Y\mid GB)-H(Y\mid a,GB)\)。两式按 \(P(GB=GB_i)=n_i/n\) 展开即得。\(\square\)

这条定理把“球内类别熵下降”从启发式指标变成以粒球为条件的互信息，并给出两个退化：单球时 \(G=I(a;Y)\)；单样本球时 \(G=0\)。

### 5.3 命题 1（全局互信息可以局部失明）

存在联合分布使 \(I(a;Y)=0\) 而 \(I(a;Y\mid GB)>0\)。

**构造**：取 \(R\sim\mathrm{Bernoulli}(1/2)\)，\(Y\sim\mathrm{Bernoulli}(1/2)\)，\(R\perp Y\)，并令

\[
a\mid R{=}0,Y{=}0\sim\mathcal{N}(0,1),\quad
a\mid R{=}0,Y{=}1\sim\mathcal{N}(\mu,1),
\]

\[
a\mid R{=}1,Y{=}0\sim\mathcal{N}(\mu,1),\quad
a\mid R{=}1,Y{=}1\sim\mathcal{N}(0,1).
\]

边缘上 \(P(a\mid Y{=}0)=P(a\mid Y{=}1)\)，故 \(I(a;Y)=0\)；但球内均值随 \(Y\) 改变，故 \(I(a;Y\mid R)>0\)。

**意义**：这就是课题 PDF 中“包间隔”的例子。全局排序会把这类字段判为无关，局部条件增益不会。

### 5.4 命题 2（一阶准则漏掉二阶协同）

设 \(a,a_1,a_2\) 独立同分布于 \(\mathrm{Bernoulli}(1/2)\)，令 \(Y=a_1\oplus a_2\oplus a\)。则

\[
I(a;Y\mid a_1)=I(a;Y\mid a_2)=0,
\qquad
I(a;Y\mid a_1,a_2)=H(Y)=1.
\]

**证明**：给定 \(a_1\)，\(Y=a_2\oplus a\) 且 \(a_2\perp a\)，故条件独立；给定 \(a_1,a_2\)，\(Y\) 是 \(a\) 的确定性函数。

**意义**：CMIM 用 \(\min_{g\in S}I(a;Y\mid g)\)，在上例中即使 \(S=\{a_1,a_2\}\) 也判 \(a\) 为零。本项目用全部已选字段构造 \(GB(S)\)，再在球内条件化，正是为补上这一维。

### 5.5 命题 3（纯度不能识别局部增益）

固定一个球：4 个样本、2 类各 2 个，故 \(\pi_i=0.5\)、\(c_i\) 与 \(r_i\) 唯一确定。设 \(a\) 把球分成两个各含 2 个样本的子组，考虑两种标签分配：

- \(Y\)：子组一为 \(\{A,A\}\)，子组二为 \(\{B,B\}\)；
- \(Y'\)：两个子组均为 \(\{A,B\}\)。

两种分配下球的几何与纯度完全相同，但

\[
G_i(a)=1-0=1,
\qquad
G'_i(a)=1-1=0.
\]

**意义**：任何只依赖 \((c_i,r_i,\pi_i)\) 的 \(\phi\) 在 \(Y\) 与 \(Y'\) 上取值相同，故纯度/几何类指标（ICC/ICD、正域、超边权重）**不能替代**球内条件熵。这不是说它们无效，而是说它们回答的是另一个问题。

---

## 6. 冗余与预算

### 6.1 冗余校正

\[
R(a\mid S)=\min_{g\in S}I\left(a;Y\mid GB(S),g\right),
\qquad
R(a\mid\emptyset)=I(a;Y).
\]

条件于字段 \(g\) 等价于条件于它在球内的取值划分，因此不需要为“划分”另设符号。取最小值意味着要求候选字段相对**每一个**已选字段都有剩余信息，是保守的冗余校正。

### 6.2 命题 4（约简与固定预算不必一致）

设 \(A=\{a_1,a_2\}\)，\(Y=a_1\oplus a_2\)。删去任一字段，剩余字段与 \(Y\) 独立，故唯一约简是 \(A\) 本身；若预算 \(B=1\)，则

\[
\mathrm{Red}(A)\cap\{S:\lvert S\rvert\le1\}=\emptyset.
\]

反向：若 \(Y=a_1\)，唯一约简为 \(\{a_1\}\)，预算 \(B=2\) 时反而宽于约简。

**意义**：GBCFS、Ze-MGM 等以求约简为目标的方法，与“固定预算下选最优子集”不是同一个问题。预算必须显式写入约束。

### 6.3 命题 5（最小剩余增益抑制重复字段）

若 \(a\) 是某个 \(g\in S\) 的函数，则

\[
I(a;Y\mid GB(S),g)=0
\quad\Longrightarrow\quad
R(a\mid S)=0.
\]

**证明**：给定 \(g\) 后 \(a\) 已被确定，\(H(Y\mid GB,g,a)=H(Y\mid GB,g)\)，条件互信息为零。

**意义**：重复字段被压到 0，而相对每个已选字段都有新信息的字段保持较高分数。这是“取最小”的正当性来源，不依赖任何上界不等式。

---

## 7. 方法

### 7.1 粒球生成

与综述的标准球形式一致：

\[
c_i=\frac{1}{n_i}\sum_{x\in X_i}x_S,
\qquad
r_i=\frac{1}{n_i}\sum_{x\in X_i}\lVert x_S-c_i\rVert_2,
\]

\[
\pi_i=\max_{c}\ p_{ic},
\qquad
p_{ic}=\frac{1}{n_i}\sum_{x\in X_i}\mathbf{1}[y=c].
\]

当 \(\pi_i<T\) 且 \(n_i\ge n_{\min}\) 时，对 \(GB_i\) 做二分子球，子中心取 2-means 解；否则停止。未选入的字段不参与本轮建球，标签只用于纯度判定。

### 7.2 固定预算贪心

\[
a_{t+1}=\arg\max_{a\in A\setminus S_t}R(a\mid S_t),
\qquad
S_{t+1}=S_t\cup\{a_{t+1}\}.
\]

停机判据为

\[
H\left(Y\mid GB(S_t)\right)<\tau
\quad\text{或}\quad
\max_{a\in A\setminus S_t}R(a\mid S_t)<\epsilon,
\]

否则跑满预算 \(B\)。最终检测器只用 \(S_B\) 训练。

### 7.3 命题 6（条件增益不单调）

\(G(a\mid S)\) 对 \(S\) 不单调，增益可以随 \(S\) 增大而上升。

**反例**：设 \(a,N\) 独立且 \(Y=a\oplus N\)，取 \(S\) 使 \(GB(S)=\Pi_N\)。则

\[
G(a\mid\emptyset)=I(a;Y)=0,
\qquad
G(a\mid S)=I(a;Y\mid N)=H(a)=1.
\]

**意义**：停机不能用“增益不再增长”。可单调的只有剩余熵 \(H(Y\mid GB(S))\)，它在粒化加细时不增。这是 §7.2 停机判据的依据，也是“逐轮重算”不能省的理由。

---

## 8. 漂移项

### 8.1 定义

现有方法用子集评分的差分排序候选：

\[
\Delta(a\mid S)=H\left(Y\mid GB(S)\right)-H\left(Y\mid GB(S\cup\{a\})\right),
\]

本项目直接用 \(G(a\mid S)\)。两者之差记为

\[
\delta(a\mid S)=\Delta(a\mid S)-G(a\mid S)
=H\left(Y\mid GB(S),a\right)-H\left(Y\mid GB(S\cup\{a\})\right).
\]

### 8.2 分解式

\[
\Delta(a\mid S)=G(a\mid S)+\delta(a\mid S).
\]

这是 \(\delta\) 的定义式，不需要单独证明。\(\delta\) 的语义是两种“知道”之差：左边是“旧粒化加上 \(a\) 的球内分组”还剩多少不确定性，右边是“用 \(S\cup\{a\}\) 重新粒化”还剩多少。

### 8.3 \(\delta\) 不可消除

\(\delta=0\) 当且仅当新粒化对“旧粒化加 \(a\)”是 \(Y\)-充分的。一个常用的充分条件是

\[
GB(S\cup\{a\})=GB(S)\vee\Pi_a ,
\]

其中 \(\Pi_a\) 表示按 \(a\) 取值形成的划分。若上式对所有 \(a\) 成立，递归展开得 \(GB(S)=\Pi_S\)，即“按已选字段的取值元组分组”。此时

\[
G(a\mid S)=I(a;Y\mid S),
\]

方法退化为标准的前向条件互信息选择，**粒球不再有任何贡献**。

所以结论是：

> \(\delta\ne0\) 不是实现缺陷，而是粒球存在的代价。粒球把 \(\Pi_S\) 的细碎单元合并为样本量足够的球，换取 \(H_i(Y)\) 的可估性；这一粗化必然使 \(\delta\ne0\)。

这是方差—偏差权衡在公式里的显式位置。工程目标因此不是消除 \(\delta\)，而是**控制**它：用 \(n_{\min}\) 与 \(T\) 调节粗化程度，并在诊断运行中同时计算 \(G\) 与 \(\Delta\)，报告 \(\lvert\delta\rvert/\lvert G\rvert\) 的中位数与 90 分位。这是“粗化是否划算”的唯一直接证据。

---

## 9. 与五篇的关系

### 9.1 继承

- 从 SFS-GBC：纯度引导的分裂、前向搜索、用粒球承载局部结构。
- 从 GBDH-FS：多粒度思想、对冗余与高阶关系的重视、逐轮选择的效率意识。
- 从 GBCFS：正域/约简视角、动态更新意识。
- 从模糊优势粒球：以熵作为评价量。
- 从 Ze-MGM：不确定性最小化的目标。

### 9.2 差异

| 维度 | 现有粒球方法 | 本项目 |
|---|---|---|
| 局部量的参数 | \((S,GB_i)\) | \((S,GB_i,a)\) |
| 评价对象 | 球有多好 | 球内加入 \(a\) 还能降多少熵 |
| 差分位置 | 先聚合，跨两套粒化做差 | 同一套粒化内先差分再聚合 |
| 冗余粒度 | 子集级 / 全局 | 球内级 / 局部条件化 |
| 局部量的角色 | 评价量 | 排序量 |
| 预算 | 约简 / 自动定长 | 显式硬预算 \(B\) |
| 搜索方向 | 剔除 / 约简 / 不定长增量 | 从空集起按 \(R(a\mid S_t)\) 逐轮加入至 \(B\) |

搜索方向上需避免把所有既有方法一概称为“剔除式”：SFS-GBC 本身采用前向搜索。本项目的定位不是“首次前向”，而是把**固定预算前向选择**与**候选字段进入 \(\phi(S,GB_i,a)\)** 绑定。相对于 FSNID 的全特征 leave-one-out 剔除，它把“删谁”改为“下一个加谁”，避免在完整字段集上反复做神经互信息估计；相对于约简式粒球方法，命题 4 表明目标从最小充分子集改为预算内最优子集。

**差分位置**这一行值得单独说明。现有方法的 \(\Delta\) 由两套粒化 \(GB(S)\) 与 \(GB(S\cup\{a\})\) 算出，差值等于“信息增量”加“粒化漂移”（§8.2）；本项目的 \(G\) 固定在 \(GB(S)\) 上，只换条件变量。后果有三：差值可单独归因于 \(a\)；排序不继承粒化的随机性；每轮只需一次粒化而非 \(\lvert A\setminus S\rvert\) 次。

**局部量的角色**这一行同样重要。现有方法把“给子集打分”和“给候选排序”绑在一起，靠评分差分来排序；本项目直接把局部量定义为排序量。代价是 \(G(a\mid S)\) 一般不是任何子集评分的差分，收益是它与固定预算下的搜索目标直接对齐。

### 9.3 退化检验

| 情形 | \(G(a\mid S)\) | 含义 |
|---|---|---|
| \(m=1\)（单球覆盖全体） | \(I(a;Y)\) | 普通 MI 滤波，与 mRMR 首项相同 |
| 每样本一球 | \(0\) | 球内无不确定性，完全失效 |
| \(GB(S)=\Pi_S\) | \(I(a;Y\mid S)\) | 标准前向条件互信息 |
| \(S=\emptyset,\ B=1\) | \(I(a;Y)\) | 与 MI-ranking 相同 |

四行合起来说明：本项目的有效性依赖 \(GB(S)\) 处在**中等粒度**——既不是全域（会失明，命题 1），也不是单样本（会归零），还不是按字段元组分组（粒球无贡献，§8.3）。粒球不是装饰，它是让 \(I(a;Y\mid GB(S))\) 有意义的那把尺子。

---

## 10. 为什么不是 \(f(x)-y\)

### 10.1 回归形式

回归任务的经验风险为

\[
\min_{\theta,S}\ \frac{1}{n}\sum_{i=1}^{n}\left\lVert f_\theta(x_{i,S})-y_i\right\rVert_2^2,
\]

残差 \(r_i=f_\theta(x_{i,S})-y_i\) 就是常说的 \(f(x)-y\) 形式。

### 10.2 分类形式

标签是离散类别，不能直接与实数输出相减。两种可行写法：

**one-hot 残差**：\(r_i=f_\theta(x_{i,S})-\mathrm{onehot}(y_i)\)，最小化 \(\lVert r_i\rVert_2^2\)，等价于 Brier 分数。

**交叉熵**：\(\min_{\theta,S}\ \frac{1}{n}\sum_i -\log f_{\theta,y_i}(x_{i,S})\)，多分类的标准形式。

### 10.3 三条不适用理由

1. **标签离散**：欧氏残差对多分类没有概率意义；one-hot + MSE 虽可写，但不如交叉熵贴合检测任务。
2. **选择是离散优化**：\(S\) 是集合，目标对 \(S\) 不可微，不能梯度下降；\(\binom{d}{B}\) 的搜索也不可行。
3. **最终指标不可微**：Macro-F1、少数类召回、攻击召回/误报率都不是可微函数，只能作外层评价。

因此本项目的做法是：用 \(R(a\mid S)\) 作可计算的过滤式代理完成离散选择，再用同预算的 Macro-F1 验证代理是否有效。最准确的目标表述是 §2.1 的双层优化，而不是 \(\min_S\sum_i\left(f(x_{i,S})-y_i\right)^2\)——后者只在回归任务或把标签强制当作数值时才成立。

---

## 11. 实验对应与实现约束

### 11.1 实验设计的数学化对应

| 实验设计 | 数学化对应 |
|---|---|
| 固定字段预算 | \(\lvert S\rvert\le B\)，\(B=\lvert S_{\mathrm{FSNID}}\rvert\) 或 \(B=5\) |
| 同预算比较 | 所有方法输出同样大小的 \(S\)，同一分类器评估 |
| 会话级划分 | \(\mathcal{S}(X_{\mathrm{tr}})\cap\mathcal{S}(X_{\mathrm{va}})=\emptyset\) 等 |
| 主/复验数据集 | \(X^{\mathrm{main}}=\text{X-IIoTID}\)，\(X^{\mathrm{rep}}=\text{Edge-IIoTset}\) |
| Macro-F1 为主 | \(\frac{1}{C+1}\sum_c\frac{2P_cR_c}{P_c+R_c}\) |
| 少数类召回 | 对样本最少的三个攻击类分别算 \(R_c\) 后取平均 |
| 攻击召回/误报率 | 合并为正常/攻击后的二分类指标 |
| 十次配对重复 | 10 次划分/种子取 \(\mathrm{mean}\pm\mathrm{std}\)，做配对检验 |
| 机制检验 | 去掉纯度指导、改同组数 K-means、取消冗余校正 |
| 搜索器对照 | \(B\le5\) 时用穷举或 beam search 检验贪心 |
| 漂移诊断 | 同时计算 \(G\) 与 \(\Delta\)，报告 \(\lvert\delta\rvert/\lvert G\rvert\) 分布（§8.3） |

### 11.2 待固定的实现细节

1. **连续字段的球内分组**：等频分箱、阈值扫描还是分位数分组？不同方式会改变 \(H_i(Y\mid a)\)。
2. **阈值 \(T\) 与 \(n_{\min}\)**：在验证集上固定，并做敏感性分析。
3. **类别字段的距离**：one-hot 后欧氏距离是否合理？是否需 Gower 距离或按字段类型加权？
4. **类别不平衡**：随机森林 class weight、重采样，或只通过 Macro-F1 评价。
5. **半径定义**：平均距离还是最大距离？本文采用平均距离（与综述一致），实施时需与代码一致。
6. **粒化确定性**：若球生成含随机初始化，则 \(G(a\mid S)\) 是随机变量，排序会抖动。须固定分裂规则或固定种子，并在论文中显式声明。
7. **预算 \(B\)**：FSNID 可复现时用其字段数，否则用 5；两种预算下的结论分别报告。

---

## 12. 结论

五篇共享

\[
\mathcal{E}(S)=\Phi\bigl(\phi(GB_1),\dots,\phi(GB_m)\bigr),
\]

差别只在 \(\phi\)。本项目的改动是把 \(\phi\) 从“球有多好”改为“球内加入 \(a\) 还能降多少熵”：

\[
\phi(GB_i,a)=H_i(Y)-H_i(Y\mid a),
\qquad
G(a\mid S)=I(a;Y\mid GB(S)).
\]

因此本项目不是“又一个粒球特征选择”，而是把粒球从**几何/依赖/图/熵的评价对象**推进为**局部条件互信息的条件变量**：

\[
\boxed{\ \text{粒球不是被评价的对象，而是条件互信息的条件。}\ }
\]

在搜索范式上，这一改动对应从“全特征剔除 / 约简”转向“固定预算前向选择”：
\[
S_0=\emptyset,\qquad
a_{t+1}=\arg\max_{a\in A\setminus S_t}R(a\mid S_t),\qquad
|S_t|\le B .
\]
前者回答“哪些字段可删”，后者回答“下一个字段名额给谁”。因此贡献可概括为：评价上把候选字段纳入粒球质量，搜索上以硬预算前向选择替代剔除式定长输出。

配套的两句话：粒球的价值不在“更细”，而在“在可估的前提下尽量细”——这正是 \(\delta\) 存在的理由；项目目标不是 \(\min_S\sum_i(f(x_{i,S})-y_i)^2\)，而是固定预算下的 Macro-F1 最大化，局部条件增益只是它的可计算代理。
