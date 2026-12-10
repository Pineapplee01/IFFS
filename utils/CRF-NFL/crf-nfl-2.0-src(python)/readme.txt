Complete Random Forest Base Noise Filtering Learing (CRFNFL)
Copyright 2016-2024, Yanlin Duan, comdyling2016@163.com; Shuyin Xia, xia_shuyin @ outlook;
Library name: generateCompleteTree.py
Main function modules:
CRT (data): Function: Create a completely random binary tree
Input: data for two-dimensional matrix data
The first column is the label [0,1], or [-1,1]
Output: a CRT tree
Tree structure: self.data: data corresponding to the current node
self.label: The sequence of node tags from the current node to the root node
self.leftChild: left subtree
self.rightChild: right subtree

filterNoise (data, tree = None, niThreshold = 3):
Function: Detects whether the sample data is a category noise - tree
Input: data for the two-dimensional matrix data, the first column for the label [0,1], or [-1,1]
tree tree tree, default is empty
niThreshold minimum noise intensity threshold, defaults to 3
Output: a row m column [0,1] array, m for the number of data samples,
A value of 1 indicates that the sample is noise data and 0 indicates no noise

CRFNFL (data, ntree = 100, niThreshold = 3):
Function: Detects sample data for category noise - forest
Input: data for the two-dimensional matrix data, the first column for the label [0,1], or [-1,1]
ntree forest scale, defaults to 100
niThreshold minimum noise intensity threshold, defaults to 3
Output: a row m column [0,1] array, m for the number of data samples,
A value of 1 indicates that the sample is noise data and 0 indicates no noise

deleteNoiseData (data, noiseOrder):
Function: Remove noise data
Input: data for the two-dimensional matrix data, the first column for the label [0,1], or [-1,1]
noiseOrder a row of columns [0,1] array, m is the number of data samples,
A value of 1 indicates that the sample is noise data and 0 indicates no noise
Output: Deletes the noise after the data

Combining the noise detection classification algorithm:
CRFNFL_kNN (traindata, testdata, ntree = 100, niThreshold = 11)
CRFNFL_BPNN (traindata, testdata, ntree = 100, niThreshold = 11)
CRFNFL_kMeansTree (traindata, testdata, ntree = 100, niThreshold = 11)
CRFNFL_SVM (traindata, testdata, ntree = 100, niThreshold = 11)
CRFNFL_LR (traindata, testdata, ntree = 100, niThreshold = 11)
CRFNFL_Cart (traindata, testdata, ntree = 100, niThreshold = 11)
Input: traindata training set; testdata test set; ntree maximum forest scale, defaults to 100; niThreshold maximum noise intensity threshold, defaults to 11
Output: Maximum classification accuracy