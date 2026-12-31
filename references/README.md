# 资料与使用范围

- 本分支以 [IFFS 主线](https://github.com/Pineapplee01/IFFS/tree/f7a8388b1fcb0911e33f1215f48dc0eb509dbe44) 为基础，目录和中文报告参考团队 [gb-lcg](https://github.com/Pineapplee01/IFFS/tree/gb-lcg)。主线已有 [refs_code](../refs_code/) 和 [refs_text](../refs_text/) 保持原样。
- 本次整理从个人工程 `gb-industrial-fs` 提取 GB_local、信息论对照和复核逻辑。见[代码对应表](../gb_feature_selection/README.md)和[成果清单](../gb_feature_selection/verified/SOURCES.csv)。原包 TrustLab 的复验、CFS 与其他外部基线的口径见[实验方法](../gb_feature_selection/verified/07_trustlab/METHODS.md)。
- [Fleuret 的 CMIM 论文](https://www.jmlr.org/papers/volume5/fleuret04a/fleuret04a.pdf)用于理解逐列取最小条件互信息。GBRS-POS 为固定预算的正域适配，GBNRS-Omega 参考 [GBNRS](https://github.com/syxiaa/GBNRS) 的思路。两者均保留历史适配版名称，不能将其成绩等同于原论文实现。
- [数据与来源](../datasets/README.md)分别说明候选和标签。新整理部分没有附带第三方原始流量、论文 PDF、模型权重和运行环境。既有材料的权利与授权仍由原作者或发布方规定。本次未替团队指定新的许可。
