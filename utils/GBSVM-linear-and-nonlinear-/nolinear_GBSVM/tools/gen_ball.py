import numpy as np
import math
from . import kernels
from . import KernelKmans
import warnings
from collections import Counter

import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

import pandas as pd

warnings.filterwarnings("ignore")  # 处理警告


class GranularBall:
    """class of the granular ball"""
    def __init__(self, data):
        """
        :param data:  Labeled data set, the "-2" column is the class label, the last column is the index of each line
        and each of the preceding columns corresponds to a feature
        """
        self.data = data[:, :]
        self.data_no_label = data[:, :-2]
        self.num, self.dim = self.data_no_label.shape
        self.center = self.data_no_label.mean(0)
        self.label, self.purity, self.r = self.__get_label_and_purity_and_r()

    def __get_label_and_purity_and_r(self):
        """
        :return: the label and purity of the granular ball.
        """
        count = Counter(self.data[:, -2])
        label = max(count, key=count.get)
        purity = count[label] / self.num
        arr=np.array(self.data_no_label)-self.center
        ar=np.square(arr)
        a=np.sqrt(np.sum(ar,1))
        r=np.sum(a)/len(self.data_no_label)
        return label, purity,r

    def split_2balls(self):
        """
        split the granular ball to 2 new balls by using 2_means.
        """
        # label_cluster = KMeans(X=self.data_no_label, n_clusters=2)[1]squared_exponential_kernel polynomial_kernel  liner_kernel
        clu = KernelKmans.Kmeans(2, kernel=kernels.squared_exponential_kernel)
        label_cluster = clu.predict(self.data_no_label)
        if sum(label_cluster == 0) and sum(label_cluster == 1):
            ball1 = GranularBall(self.data[label_cluster == 0, :])
            ball2 = GranularBall(self.data[label_cluster == 1, :])
        else:
            ball1 = GranularBall(self.data[0:1, :])
            ball2 = GranularBall(self.data[1:, :])
        return ball1, ball2


class GBList:
    """class of the list of granular ball"""
    def __init__(self, data=None, kernel_type = 'gaussian'):
        self.data = data[:, :]
        self.granular_balls = [GranularBall(self.data)]  # gbs is initialized with all data
        self.kernels = {
            # 'linear': self.kernel_linear,
            # 'quadratic': self.kernel_quadratic,
            'gaussian': self.kernel_gaussian
        }
        self.kernel_type = kernel_type
        self.Ker = self.K()
    def init_granular_balls(self, purity=1, min_sample=1):
        """
        Split the balls, initialize the balls list.
        :param purity: If the purity of a ball is greater than this value, stop splitting.
        :param min_sample: If the number of samples of a ball is less than this value, stop splitting.
        """
        ll = len(self.granular_balls)
        i = 0
        while True:
            if self.granular_balls[i].purity < purity and self.granular_balls[i].num > min_sample:
                split_balls = self.granular_balls[i].split_2balls()
                self.granular_balls[i] = split_balls[0]
                self.granular_balls.append(split_balls[1])
                ll += 1
            else:
                i += 1
            if i >= ll:
                break
        self.data = self.get_data()

    def get_data_size(self):
        return list(map(lambda x: len(x.data), self.granular_balls))

    def get_purity(self):
        return list(map(lambda x: x.purity, self.granular_balls))

    def get_center(self):
        """
        :return: the center of each ball.
        """
        return np.array(list(map(lambda x: x.center, self.granular_balls)))

    def get_r(self):
        """
        :return: 返回半径r
        """
        return np.array(list(map(lambda x: x.r, self.granular_balls)))

    def get_data(self):
        """
        :return: Data from all existing granular balls in the GBlist.
        """
        list_data = [ball.data for ball in self.granular_balls]
        return np.vstack(list_data)
    def del_ball(self,purty=0.,num_data=0):
        T_ball = []
        T1_ball = []
        for ball in self.granular_balls:
            if ball.purity >= purty and ball.num >= num_data:
                T_ball.append(ball)
        if len(T_ball) >= 2:
            self.granular_balls = T_ball.copy()
        else:
            for ball in self.granular_balls:
                if ball.purity >= purty:
                    T1_ball.append(ball)
            self.granular_balls = T1_ball.copy()
        self.data = self.get_data()


    def K(self):  ##核函数矩阵
        kernel = self.kernels[self.kernel_type]
        KK = np.zeros((len(self.data), len(self.data)))
        for i in range(len(self.data)):
            for j in range(len(self.data)):
                KK[i, j] = kernel(self.data[i][:-1], self.data[j][:-1])#N_data是带有标签的，应该不取标签进行计算
        return KK


    def CC(self, i, ball, j, granular_balls):
        x_i = ball[i]
        x_j = granular_balls[j]
        k12 = 0
        for i2 in range(len(x_i)):
            for j2 in range(len(x_j)):
                # print("x_i[i2][-1], x_j[j2][-1]", x_i[i2][-1], x_j[j2][-1])
                k12 = k12 + self.Ker[int(x_i[i2][-1]), int(x_j[j2][-1])]
        k13 = k12 / (len(x_i) * len(x_j))
        return k13
    def split_balls(self,data):
        data_no_label = data[:, :-2]
        """
        split the granular ball to 2 new balls by using 2_means.
        """
        # label_cluster = KMeans(X=self.data_no_label, n_clusters=2)[1]squared_exponential_kernel polynomial_kernel  liner_kernel
        clu = KernelKmans.Kmeans(2, kernel=kernels.squared_exponential_kernel)
        label_cluster = clu.predict(data_no_label)
        if sum(label_cluster == 0) and sum(label_cluster == 1):
            ball1 = GranularBall(data[label_cluster == 0, :])
            ball2 = GranularBall(data[label_cluster == 1, :])
        else:
            # ball1 = GranularBall(data)
            # ball2 = []
            ball1 = GranularBall(data[0:1, :])
            ball2 = GranularBall(data[1:, :])
        return ball1, ball2

    ###求解半径
    def R(self,i, granular_balls):
        R_i = 0
        ball = granular_balls[i]
        for ii in range(len(ball)):
            R_ = self.Ker[int(ball[ii][-1]), int(ball[ii][-1])] + self.CC(i, granular_balls, i, granular_balls)
            t = 0
            for j in range(len(ball)):
                t = t + self.Ker[int(ball[ii][-1]), int(ball[j][-1])]
            R_i = R_i + math.sqrt(R_ - 2 * (t / len(ball)))
        R = R_i / len(ball)
        return R
    def label(self,data_a):
        # data_a = data_a.data
        count = Counter(data_a[:, -2])
        label_1 = max(count, key=count.get)
        return label_1

    def overlap_resolve(self, min_sam):
        ball_all = np.array(self.granular_balls)
        Ball_list = []
        for i in ball_all:
            Ball_list.append(i.data)
        ballsNum = len(Ball_list)
        print("ballsNum", ballsNum)
        j = 0
        ball = []
        while True:
            if len(ball) == 0:
                ball.append(Ball_list[j])
                j += 1
            else:
                flag = False
                for i in range(len(ball)):
                    if self.label(ball[i]) != self.label(Ball_list[j]) and self.CC(i, ball, j, Ball_list) < (
                            self.R(i, ball) + self.R(j, Ball_list)) and self.R(j, Ball_list) > 0:
                        # if two ball's label is different and overlapped，in this step,we can continut split positive domain can keep boundary region don't change, but this measure is unnecessary
                        balls = self.split_balls(Ball_list[j])
                        if len(balls) == 0:
                            Ball_list.pop(j)
                            ballsNum -= 1
                            continue
                        if len(balls) > 1:
                            Ball_list[j] = balls[0].data
                            Ball_list.extend([balls[1].data])
                            ballsNum += len(balls) - 1
                            flag = True
                        else:
                            Ball_list[j] = balls[0].data
                if flag == True:
                    continue
                else:
                #     # print(8)
                    ball.append(Ball_list[j])
                    j += 1

            if j >= ballsNum:
                break
        self.granular_balls = Ball_list
        return Ball_list

    def kernel_gaussian(self, x, y, sigma=1):
        # 高斯核函数
        """Returns the gaussian similarity of arrays 'x' and 'y' with
        kernel width paramenter 'sigma' (set to 1 by default)"""

        if np.ndim(x) == 1 and np.ndim(y) == 1:
            result = np.exp(-(np.linalg.norm(x - y, 2)) ** 2 / (2 * sigma ** 2))
        elif (np.ndim(x) > 1 and np.ndim(y) == 1) or (np.ndim(x) == 1 and np.ndim(y) > 1):
            result = np.exp(-(np.linalg.norm(x - y, 2, axis=1) ** 2) / (2 * sigma ** 2))
        elif np.ndim(x) > 1 and np.ndim(y) > 1:
            result = np.exp(-(np.linalg.norm(x[:, np.newaxis] - y[np.newaxis, :], 2, axis=2) ** 2) / (2 * sigma ** 2))
        return result

def label(data_a):
    # data_a = data_a.data
    count = Counter(data_a[:, -2])
    label_1 = max(count, key=count.get)
    return label_1

def generate_ball_data(data,pur,delbals):
    num, dim = data[:, :-1].shape
    index = np.array(range(num)).reshape(num, 1)  # column of index
    data = np.hstack((data, index))  # Add the index column to the last column of the data
    # step 1.
    gb = GBList(data, kernel_type='gaussian')  # create the list of granular balls
    gb.init_granular_balls(purity=pur, min_sample=1)  # initialize the list
    # gb.del_ball(num_data=delbals)
    gb.overlap_resolve(1)
    # centers = gb.get_center().tolist()
    # rs = gb.get_r().tolist()
    # print(type(centers[0]))

    granular_balls = []
    balldata = []  # 检验
    for i in range(len(gb.granular_balls)):
        a = []
        # a.append(centers[i])
        # a.append(rs[i])
        # print(data[i][-2])
        granular_balls.append(gb.granular_balls[i].data.tolist())
        if label(gb.granular_balls[i]) == -1:
            a.append(-1)
        elif label(gb.granular_balls[i]) == 1:
            a.append(1)
        balldata.append(a)
    # print(balldata[0])
    return balldata, granular_balls



def gen_balls(data,pur,delbals):
    # df=pd.read_csv(url,header=None)
    # data=df.values
    # print(data.shape)
    # print(data[0],"data0")
    balls, granular_balls = generate_ball_data(data, pur=pur, delbals=delbals)
    R_balls = []
    for i in balls:
        t_ball=[]
        t_ball.append(i[0])
        # t_ball.append(i[1])
        # t_ball.append(i[2])
        R_balls.append(t_ball)
    print("粒球数量：", len(R_balls))
    return R_balls, granular_balls
    """
    with open(savurl, "w", newline='', encoding="utf-8") as jg:
        writ = csv.writer(jg)
        for i in balls:
            writ.writerow([i[0],i[1],i[2]])
url="D:\\py\\粒球SVM_精度\噪声数据集\\sonartrainN0.1.csv"
pur=0.94
delbals=3
savurl="D:\\py\\粒球SVM_精度\粒球数据\\球sonartrainN0.1.csv"
gen_balls(url,pur,delbals,savurl)
"""