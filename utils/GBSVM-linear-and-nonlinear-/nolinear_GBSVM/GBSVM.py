from __future__ import division, print_function
import csv, os,sys
import numpy as np
from SVM_kenel import SVM
from tools.addNoisy import recreat_data
from tools.devitedata import Dive_Data
from tools.gen_ball import gen_balls

filepath = os.path.dirname(os.path.abspath(__file__))


def readData(filename, header=True):
    data, header = [], None
    with open(filename, 'rt') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',')
        if header:
            header = spamreader.next()
        for row in spamreader:
            data.append(row)
    return (np.array(data), np.array(header))


def calc_acc(y, y_hat):
    idx = np.where(y_hat == 1)
    TP = np.sum(y_hat[idx] == y[idx])
    idx = np.where(y_hat == -1)
    TN = np.sum(y_hat[idx] == y[idx])
    return float(TP + TN) / len(y)


def main(C=1.0, kernel_type='gaussian', epsilon=0.001):
    # Load data filename='UCI/fourclass.csv',quadratic
    datae = ["fourclass"]
    for i in range(len(datae)):
        urlz = r"E:\lianxiaoyu\GBSVM\最终代码\GBSVMcode\UCI\\" + datae[i] + ".csv"
        name = datae[i]
        nor = True
        pr = 0.2
        for j in range(2, 3):  # 噪声率
            Li_SVM_acc = 0
            Noisy = 0.05 * j
            for k in range(4):  # 取平均
                T_Li_SVM_acc = 0
                train, test = Dive_Data(urlz, nor, pr)
                train = np.array(train)
                test_x = []
                test_y = []
                for t in range(len(test)):
                    test_x.append(test[t][:-1])
                    test_y.append(test[t][-1])
                test_x = np.array(test_x)
                train_x = []
                train_y = []
                for t in range(len(train)):
                    train_x.append(train[t][:-1])
                    train_y.append(train[t][-1])
                train_x = np.array(train_x)
                train_y = np.array(train_y)
                N_data = recreat_data(train, Noisy)
                N_data = np.array(N_data)  # np.array()把列表转化为数组
                # plot_data(N_data)
                print("N_data ", len(N_data))
                pur = 0
                Test_acc = 0
                for l in range(0, 21):  # 纯度
                    pur = 1 - 0.015 * l
                    # for m in range(2, 5):  # 粒球大小
                    #     num = m * 1
                    print("pur", pur)
                    num = 0
                    datab, granular_balls = gen_balls(N_data, pur=pur, delbals=num)  # generate balls
                    #获取数据中心点，半径，标签
                    if len(datab) >= 2:
                        # print('len(datab)*********',len(datab))
                        y = []
                        for ii in datab:
                            y.append(ii[-1])
                            # Initialize model
                        y = np.array(y)
                        # print("y", y)
                        model = SVM(kernel_type=kernel_type, C=C, epsilon=epsilon, N_data=N_data)
                        # Fit model
                        alpha, R, C_C = model.fit(y, granular_balls)
                        # Support vector count
                        # print("test", test_x)
                        # Make prediction做预测
                        y_hat = model.predict(alpha, y, R, granular_balls, C_C,train_x)
                        # print(train_y, y_hat)
                        # Calculate accuracy
                        acc_train = calc_acc(train_y, y_hat)
                        y_test = model.predict(alpha, y, R, granular_balls, C_C, test_x)

                        test_y = np.array(test_y)

                        # Calculate accuracy
                        acc_test = calc_acc(test_y, y_test)
                        # print("acc_train, acc_test", acc_train, acc_test)
                    else:
                        acc_train = 0
                        acc_test = 0
                    if acc_train > T_Li_SVM_acc:
                        T_Li_SVM_acc = acc_train
                        Test_acc = acc_test
                    # y_hat = model.predict(test_x)
                    # # print(y)
                    # test_y = np.array(test_y)
                    # # print(test_y)
                    #
                    # # Calculate accuracy
                    # acc = calc_acc(test_y, y_hat)
                    # print("Support vector count: %d" % (sv_count))
                    # print("bias:\t\t%.3f" % (model.b))
                    # print("w:\t\t" + str(model.w))
                    # print("accuracy:\t%.3f" % (acc))
                    print("T_Li_SVM_acc", T_Li_SVM_acc, Test_acc)
                    # print("Converged after %d iterations" % (iterations))
                Li_SVM_acc += Test_acc
            print("C",C, name, "noisy", str(Noisy), "accuracy:", Li_SVM_acc/4)


if __name__ == '__main__':
    kernel_type = 'gaussian'
    # for ii in range(1, 5):gaussian quadraticlinear
    #     C = 1 * ii
    C = 1
    epsilon = 0.0001
    main(kernel_type=kernel_type, C=C, epsilon=epsilon)