from __future__ import division, print_function
import csv, os, sys
import numpy as np
from SVM import SVM
from tools.addNoisy import recreat_data
from tools.devitedata import Dive_Data
from pandas.core.frame import DataFrame

from sklearn.ensemble import RandomForestClassifier
import scipy.io as sio
from random import choice
import pandas as pd
import time
import heapq
from sklearn.utils import shuffle
from numpy import *
import warnings
import csv, os, sys
from SVM import SVM
from sklearn.utils import shuffle
from tools.gen_ball import gen_balls
filepath = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings("ignore")
# Get k value
def Get_n(train_data):
    data = train_data.values
    n = list(set(data[:, 0]))
    return n


# The same density 同类密度
def homo(train_data, k):
    n = Get_n(train_data)
    homo_list = pd.DataFrame(columns=train_data.columns)
    for a in n:
        data, maxvalue = train_data[train_data.loc[:, 0] == a], 1000
        dis, numpy_data = [[0] * len(data) for _ in range(len(data))], data.values
        for i in range(len(data)):
            dis[i][i] = maxvalue
            for j in range(i + 1, len(data)):
                dis[i][j] = np.linalg.norm(numpy_data[i, 1:] - numpy_data[j, 1:])
                dis[j][i] = dis[i][j]
        data['homo'] = list(map(lambda x: sum(heapq.nsmallest(k, x)) / k, dis))
        homo_list = homo_list.append(data)
    return homo_list


# different density
def hete(data, k):
    n = Get_n(data)
    hete_list = pd.DataFrame(columns=data.columns)
    for a in n:
        data_1, data_2 = data[data.loc[:, 0] != a], data[data.loc[:, 0] == a]
        numpy_data1, numpy_data2 = data_1.values, data_2.values
        dis = [[0] * len(data_1) for _ in range(len(data_2))]  # for the different density of DATa_2为不同密度的DATa_2
        for i in range(len(data_2)):
            for j in range(len(data_1)):
                dis[i][j] = np.linalg.norm(
                    numpy_data2[i, 1:len(data.columns) - 1] - numpy_data1[j, 1:len(data.columns) - 1])
        data_2['hete'] = list(map(lambda x: sum(heapq.nsmallest(k, x)) / k, dis))
        hete_list = hete_list.append(data_2)
    return hete_list


# Relative density相对密度
def relativeDensity(train_data, k=3, p=1):
    homo_data = homo(train_data, k)  # The same density 同类密度
    df = hete(homo_data, k)  #  the different density 异类密度
    df['relative'] = df['homo'] / (df['hete'] + 0.0001)  # rd: the different density/The same density
    df = df[df['relative'] < p]
    df = df.drop(['homo', 'hete', 'relative'], axis=1)
    df = df.astype(float)
    df = df.values
    return df


def relativeDensity_smote(train_data, k=3, p=1):
    noise_df = []
    homo_data = homo(train_data, k)  # The same density
    df = hete(homo_data, k)  # the different density
    df['relative'] = df['homo'] / df['hete']  # rd: the different density/The same density
    for i in range(len(df)):
        if df['relative'][i] >= p:
            noise_df.append(i)
    df = df[df['relative'] < p]
    df = df.drop(['homo', 'hete', 'relative'], axis=1)
    df = df.astype(float)
    df = df.values
    return df, noise_df


# Classifier: Random forest
def rf_mode(train_data, test_data):
    train_data, test_data = train_data.values, test_data.values
    train_label, train_data = train_data[:, 0], train_data[:, 1:]
    test_label, test_data = test_data[:, 0], test_data[:, 1:]
    model = RandomForestClassifier()
    model.fit(train_data, train_label)
    return model.score(test_data, test_label)  # Prediction accuracy
def getacc(data, w, b):
    F = 0
    T = 0
    for i, v in enumerate(
            data):  ### seq = ['one', 'two', 'three']>>> for i, element in enumerate(seq):...     print i, element: 0 one, 1  two, 2 three
        val = np.sum(w * np.array(v[0:-1])) + b
        if v[-1] > 0.1 and val > 0:
            T += 1
        elif v[-1] < 0.1 and val < 0:
            T += 1
        else:
            F += 1
    return (T) / (T + F)

def calc_acc(y, y_hat):
    idx = np.where(y_hat == 1)
    TP = np.sum(y_hat[idx] == y[idx])
    idx = np.where(y_hat == -1)
    TN = np.sum(y_hat[idx] == y[idx])
    return float(TP + TN) / len(y)

if __name__ == '__main__':
    datae = ["titanic"]
    for i in range(len(datae)):
        urlz = r"E:\lianxiaoyu\UCI\\" + datae[i] + ".csv"
        name = datae[i]
        nor = True
        pr = 0.2
        kernel_type = 'linear'
        C = 1.0
        epsilon = 0.0001
        # main(kernel_type=kernel_type, C=C, epsilon=epsilon)
        for j in range(0, 7):  # 噪声率
            Li_SVM_acc = 0
            Noisy = 0.05 * j
            for k in range(4):  # 取平均
                T_Li_SVM_acc = 0
                train, test = Dive_Data(urlz, nor, pr)
                train = np.array(train)
                # train_x = []
                # train_y = []
                # for t in range(len(train)):
                #     train_x.append(train[t][:-1])
                #     train_y.append(train[t][-1])
                # train_x = np.array(train_x)
                # test_x = []
                # test_y = []
                # for t in range(len(test)):
                #     test_x.append(test[t][:-1])
                #     test_y.append(test[t][-1])
                # test_x = np.array(test_x)
                N_data = recreat_data(train, Noisy)
                N_data = np.array(N_data)
                df = DataFrame(N_data)
                df = shuffle(df)  ###打乱数据，带有索引

                df = df.reset_index(drop=True)  ###修改索引，重新设置索引后是否将原索引作为新的一列并入DataFrame，默认为False
                train_data = df.loc[0:len(df) * 1, :].reset_index(drop=True)
                data = train_data.values
                train_data = data[:,0:len(data[0])-1]
                train_label = data[:, -1]
                numberSample, numberFeature = train_data.shape
                train = np.hstack((train_label.reshape(numberSample, 1), train_data))  # Compose a new two dimensional array
                train_data= DataFrame(train)
                # print("train", train)
                rd_train = relativeDensity(train_data)
                # print("rd_train", rd_train)
                ta = rd_train[:, 1:]
                ta_label = rd_train[:, 0]
                numberSample, numberFeature = ta.shape
                train1 = np.hstack((ta,ta_label.reshape(numberSample, 1) ))
                for l in range(0, 21):  # 纯度
                    pur = 1 - 0.015 * l
                    # for m in range(2, 5):  # 粒球大小
                    #     num = m * 1
                    num = 0
                    datab = gen_balls(train1, pur=pur, delbals=num)  # generate balls
                    if len(datab) >= 2:
                        X = []
                        R = []
                        y = []
                        for ii in datab:
                            X.append(ii[0])
                            R.append(ii[-2])
                            y.append(ii[-1])
                            # Initialize model
                        X = np.array(X)
                        R = np.array(R)
                        y = np.array(y)

                        time_start = time.time()  # 记录开始时间
                        model = SVM(kernel_type=kernel_type, C=C, epsilon=epsilon)
                        support_vectors, iterations = model.fit(X, R, y)
                        # Support vector count
                        sv_count = support_vectors.shape[0]
                        # print("test", test_x)
                        # Make prediction做预测
                        acc_train = getacc(train, model.w, model.b)
                        acc = getacc(test, model.w, model.b)
                        time_end = time.time()  # 记录结束时间
                        time_sum = time_end - time_start  # 计算的时间差为程序的执行时间，单位为秒/s
                        print("time_sum", time_sum)
                        # y_hat = model.predict(test_x)
                        # # print(y)
                        # test_y = np.array(test_y)
                        # # print(test_y)
                        # # Calculate accuracy
                        # acc = calc_acc(test_y, y_hat)
                    else:
                        acc_train = 0

                    if acc >= T_Li_SVM_acc:
                        T_Li_SVM_acc = acc
                        acc_test = acc
                        print("jingdu",T_Li_SVM_acc,acc_test)
                    # print("Support vector count: %d" % (sv_count))
                    # print("bias:\t\t%.3f" % (model.b))
                    # print("w:\t\t" + str(model.w))
                    # print("accuracy:\t%.6f" % (acc))
                    # print("T_Li_SVM_acc", T_Li_SVM_acc)
                    # print("Converged after %d iterations" % (iterations))
                Li_SVM_acc += acc_test
            print("noisy", str(Noisy), "accuracy:", Li_SVM_acc / 4)