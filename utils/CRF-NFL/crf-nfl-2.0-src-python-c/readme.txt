Complete Random Forest base Noise Filtering Learing(CRFNFL)
Copyright 2016-2024, Yanlin Duan, comdyling2016@163.com; Shuyin Xia,xia_shuyin@outlook; 
库名：generateCompleteTree.py
主要函数模块：
CRT(data)：功能：建立完全随机二叉树
		   输入：data 为二维矩阵数据
		         第一列为标签[0,1]，或者[-1,1]
		   输出：一棵CRT树
				 树的结构：self.data：当前节点对应的数据
						   self.label:从当前节点到根节点的节点标签序列
						   self.leftChild:左子树
						   self.rightChild:右子树

filterNoise(data,tree=None,niThreshold=3):
			功能：检测样本数据是否为类别噪声——树
			输入：data 为二维矩阵数据,第一列为标签[0,1]，或者[-1,1]
				  tree CRT树，默认为空
				  niThreshold 最小噪声强度阈值，默认为3
			输出：一行m列的[0,1]数组，m为data样本个数，
				  值为1表示该样本为噪声数据，0表示不是噪声

CRFNFL(data,ntree=100,niThreshold=3):
			功能：检测样本数据是否为类别噪声——森林  
			输入：data 为二维矩阵数据,第一列为标签[0,1]，或者[-1,1]
				  ntree 森林规模，默认为100
				  niThreshold 最小噪声强度阈值，默认为3
			输出：一行m列的[0,1]数组，m为data样本个数，
				  值为1表示该样本为噪声数据，0表示不是噪声		   

deleteNoiseData(data,noiseOrder):
			功能：删除噪声数据
			输入：data 为二维矩阵数据,第一列为标签[0,1]，或者[-1,1]
				  noiseOrder 一行m列的[0,1]数组，m为data样本个数，
				             值为1表示该样本为噪声数据，0表示不是噪声
			输出：删除噪声后的数据

结合噪声检测的分类算法：
CRFNFL_kNN(traindata,testdata,ntree=100，niThreshold=11)
CRFNFL_BPNN(traindata,testdata,ntree=100,niThreshold=11)
CRFNFL_kMeansTree(traindata,testdata,ntree=100,niThreshold=11)
CRFNFL_SVM(traindata,testdata,ntree=100,niThreshold=11)
CRFNFL_LR(traindata,testdata,ntree=100,niThreshold=11)
CRFNFL_Cart(traindata,testdata,ntree=100,niThreshold=11)
			输入：traindata训练集;testdata测试集;ntree最大森林规模，默认为100;niThreshold最大噪声强度阈值，默认为11
			输出：最大分类精度