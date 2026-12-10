All functions on the data format require the first column as the category label value.
The file CRFNFL.m implements the function of removing noise;
The file parallel_CRFNFL.m is its parallel method, Ding Xin completed;
The file CRFNFL_KNN.m achieves the change of the forest scale from 10: 10: 100, the noise intensity changes from 2: 1: 11, the grid search the optimal precision knn algorithm, and outputs the optimal precision and the corresponding parameters;
The file CRFNFL_BPNN.m achieves the change of forest scale from 10: 10: 100, the noise intensity changes from 2: 1: 11, the grid search for the best precision BPNN algorithm, and outputs the optimal precision and the corresponding parameters;
The file CRFNFL_SVM.m achieves a change in the size of the forest from 10: 10: 100, the noise intensity changes from 2: 1: 11, and searches for the optimal accuracy SVM algorithm, and outputs the optimal precision and the corresponding parameters.
The file CRFNFL_LR.m implements the Logical regression algorithm with the change of the forest scale from 10: 10: 100, the noise intensity from 2: 1: 11, and the optimal precision of the grid search, and outputs the optimal precision and the corresponding parameters.
The file CRFNFL_CART.m implements the Decision Tree algorithm with the change of the forest scale from 10: 10: 100, the noise intensity from 2: 1: 11, and the optimal accuracy of the grid search, and outputs the optimal precision and the corresponding parameters.
The file CRFNFL_kMeansTree.m implements the k means tree algorithm with the change of the forest scale from 10: 10: 100, the noise intensity changes from 2: 1: 11, and searches the optimal precision of the grid, and outputs the optimal precision and the corresponding parameters.

According to this framework analogy can write other basic classification algorithm noise detection algorithm.

Simple decision tree (forest) noise detection steps:
Oriented data: training data traindata1 (data required first column for category tag values)
Input parameters: traindata1 training data set; ni-threshold noise intensity threshold
Output results: De-noised training data traindata2
1. randomly select the dividing point, the data is divided into two parts to create a binary tree, the corresponding data corresponding to each node as the label of the node label; until the sample data to meet the leaf node so far;
2. Traverse the random tree, statistics the history of all data samples of the parent node tag sequence, that is, from the leaf to the root of the tag sequence;
3. Check the number of changes between the first two changes in the tag sequence, the samples larger than nithreshold are treated as category noise data and removed from traindata1;
4. Output the denoised training data set traindata2.