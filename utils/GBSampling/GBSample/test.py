import csv
import random

import matplotlib.pyplot as plt
from sklearn import svm, tree
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import scipy.io as sio
import warnings
from GBS_list import GBS_Imbalanced
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def fitClass(X_train, Y_train, X_test, Y_test, ClassMothed):
    if ClassMothed == 'SVM':
        clf = svm.SVC(C=1, kernel='rbf', gamma=20, decision_function_shape='ovr')
    elif ClassMothed == 'LR':
        clf = LogisticRegression()
    elif ClassMothed == 'BPNN':
        clf = MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(15,), random_state=1)
    elif ClassMothed == 'KNN':
        clf = KNeighborsClassifier(n_neighbors=3)
    elif ClassMothed == 'DT':
        clf = tree.DecisionTreeRegressor()
    elif ClassMothed == 'GBDT':
        clf = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0, max_depth=1, random_state=0)
    elif ClassMothed == 'XGBoost':
        clf = XGBClassifier()
    elif ClassMothed == 'lightGBM':
        clf = LGBMClassifier()

    try:
        clf.fit(X_train, Y_train)
    except:
        return 0.0, 0.0
    Y_te = clf.predict(X_test)

    # print()
    # label_1 正类，label_2 负类
    if(len(Y_test[Y_test == -1.]) > len(Y_test[Y_test == 1])):
        label_1 = -1.
        label_2 = 1.
    else:
        label_1 = 1.
        label_2 = -1.

    TP, FP, FN, TN = 0, 0, 0, 0
    number_smaple = len(Y_test)
    for i in range(number_smaple):
        if(Y_te[i] == label_1 and Y_test[i] == label_1 ):
            TP += 1
        elif(Y_te[i] == label_1 and Y_test[i] == label_2 ):
            FP += 1
        elif(Y_te[i] == label_2 and Y_test[i] == label_1 ):
            FN += 1
        else:
            TN += 1

    # print(TP,FP,FN,TN)

    P = TP / (TP + FP)
    R = TP / (TP + FN)
    S = TN / (TN + FP)
    F_measure = 2 * P * R / (P + R)
    G_mean = (R * S) ** 0.5

    return F_measure, G_mean

def plt_Data(data, label):
    color = {0: 'r', 1: 'g', 2: 'k', 3: 'b', 4: 'y'}
    plt.figure(figsize=(5, 5))
    plt.axis([0, 1, 0, 1])

    print(set(label))
    j = 0
    for i in set(label):
        data0 = data[np.where(label == i)[0]]
        plt.plot(data0[:, 0], data0[:, 1], '.', color=color[j], markersize=5)
        j += 1
    plt.show()

def DataChange(train_label, noise):
    smapleNumber = train_label.shape[0]
    data = np.random.rand(smapleNumber, 1)
    data = data * 10 - np.ones((smapleNumber, 1)) * noise * 10
    data[np.nonzero(data[:, 0] < 0), :] = -1
    data[np.nonzero(data[:, 0] >= 0), :] = 1
    new_train_label = np.multiply(data, train_label.reshape(smapleNumber, 1))
    return new_train_label[:, 0]

def main(purity):
    key = 'fourclass'


    fp = sio.loadmat("dataset16.mat")
    data = fp['fourclass']
    # train_data = data[:, li:]
    # train_label = data[:, 0]
    # train_data = MinMaxScaler().fit_transform(train_data)
    # plt_Data(train_data, train_label)


    warnings.filterwarnings("ignore")  # 忽略警告
    fp = sio.loadmat("dataset16.mat")
    data = fp[key]

    if (data[data[:, 0] == -1., :].shape[0] == 0):
        data[data[:, 0] == 0.0, 0] = -1.

    if(data[data[:, 0] == -1.,:].shape[0] > data[data[:, 0] == 1.,:].shape[0]):
        many_data = data[data[:, 0] == -1., :]
        less_data_1 = data[data[:, 0] == 1., :]
        many_number = int(many_data.shape[0] / 3)
        less_data = less_data_1[:many_number,:]
    else:
        many_data = data[data[:, 0] == 1., :]
        less_data_1 = data[data[:, 0] == -1., :]
        many_number = int(many_data.shape[0] / 3)
        less_data = less_data_1[:many_number, :]
    many_data_1,many_data_2 = train_test_split(many_data, test_size=0.2)
    less_data_1,less_data_2 = train_test_split(less_data, test_size=0.2)

    train = np.vstack((many_data_1, less_data_1))
    test = np.vstack((many_data_2, less_data_2))

    X_train = train[:, 1:]
    Y_train = train[:, 0]
    # X_test = test[:, li:]
    # Y_test = test[:, 0]
    # print(X_train.shape)


    Y_train = DataChange(Y_train, 0.05)

    X_train = MinMaxScaler().fit_transform(X_train)

    GBSX_train, GBSY_train = GBS_Imbalanced.main(X_train, Y_train, purity)


    # GBSX_train = MinMaxScaler().fit_transform(GBSX_train)
    plt_Data(X_train, Y_train)
    plt_Data(GBSX_train, GBSY_train)




if __name__ == '__main__':
    main(0.94)
    # puritys = [0.8, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96,
    #            0.97, 0.98, 0.99, li.00]
    # for i in puritys:
    #     main(i)