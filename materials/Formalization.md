# 固定预算下的候选评价

[研究动机](Motivation.md) · [实现](Method.md)

设候选字段集合为 $A$，每个来源独立选择 $S_k\subseteq A$ 且 $|S_k|=k$。用训练折产生选择路径。外层评价量为用所选数值列重新训练的检测器在外折上的 Macro-F1。选择时只使用训练数据，不查询这个评价量。

## 局部得分

在当前训练半组，将已有列 $S$ 的数值向量递归二分形成球编号 $B$。对离散化候选 $Z_a$，使用同一分区计算

$$
G_h(a\mid S)=\sum_b p_h(b)\{H_h(Y\mid B=b)-H_h(Y\mid B=b,Z_a)\}
=I_h((B,Z_a);Y)-I_h(B;Y).
$$

等式来自互信息链式法则。实现中先对球号与候选编码构造联合编号，再求两项差，见 [local_gains](../gb_feature_selection/gbfs/information.py)。分箱、分区和经验频率都在该半组确定。两个半组的得分等权平均。球号是对已有列的粗化，估计量不等于以全部连续列为条件的真实互信息。

## 复核和决策

每步形成至多六个候选 $C(S)$。记两个训练半组为 $T_1,T_2$，复核模型集合为 $\mathcal M=\{\mathrm{ET},\mathrm{LR}\}$，则

$$
V(S\cup\{a\})=\frac14\sum_{h=1}^2\sum_{m\in\mathcal M}
\mathrm{MacroF1}\big(m_{T_h,S\cup\{a\}},T_{3-h}\big).
$$

在 $C(S)$ 中选择 $V$ 最大的候选。分半互换复用了同一个选列前缀，存在训练内选择偏差。最终通过未参与决策的外折检查路径质量。

## 区分三个条件量

- GB_local 在半组内给定球编号后求增益，用于提名。
- CMIM6_split 在每半组对各个已选离散字段分别求条件互信息，取最小后再平均，用于提名。
- 原包 TrustLab 在每个球内二分，另对每个已选列做条件化，先跨球加权，再跨已选列取最小，直接贪心选择。[复验细节](../gb_feature_selection/verified/07_trustlab/METHODS.md)
