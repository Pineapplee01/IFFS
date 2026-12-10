# the effect of sample size on attribute reduction algorithms based on L2-norm

import copy
import csv
import random
import time
import numpy as np
from sklearn.cluster import KMeans
import warnings
from collections import Counter
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from 工具包.weight import Weight

warnings.filterwarnings("ignore")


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
        self.label, self.purity = self.__get_label_and_purity()

    def __get_label_and_purity(self):
        """
        :return: the label and purity of the granular ball.
        """
        count = Counter(self.data[:, -2])
        label = max(count, key=count.get)
        purity = count[label] / self.num
        return label, purity

    def split_2balls(self):
        """
        split the granular ball to 2 new balls by using 2_means.
        """
        # label_cluster = KMeans(X=self.data_no_label, n_clusters=2)[1]
        clu = KMeans(n_clusters=2).fit(self.data_no_label)
        label_cluster = clu.labels_
        if sum(label_cluster == 0) and sum(label_cluster == 1):
            ball1 = GranularBall(self.data[label_cluster == 0, :])
            ball2 = GranularBall(self.data[label_cluster == 1, :])
        else:
            ball1 = GranularBall(self.data[0:1, :])
            ball2 = GranularBall(self.data[1:, :])
        return ball1, ball2


class GBList:
    """class of the list of granular ball"""

    def __init__(self, data=None):
        self.data = data[:, :]
        self.granular_balls = [GranularBall(self.data)]  # gbs is initialized with all data

    def init_granular_balls(self, purity=1.0, min_sample=1):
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

    def get_data(self):
        """
        :return: Data from all existing granular balls in the GBlist.
        """
        list_data = [ball.data for ball in self.granular_balls]
        return np.vstack(list_data)

    def del_balls(self, purity=0, num_data=0):
        """
        Deleting the balls that meets following conditions from the list, updating self.granular_balls and self.data.
        :param purity: delete the balls that purity is large than this value.
        :param num_data: delete the balls that the number of samples is large than this value.
        :return: None
        """
        self.granular_balls = [ball for ball in self.granular_balls if ball.purity >= purity and ball.num >= num_data]
        self.data = self.get_data()

    def re_k_means(self):
        """
        Global k-means clustering for data with the center of the ball as the initial center point.
        """
        k = len(self.granular_balls)
        # label_cluster = KMeans(X=self.data[:, :-2], n_clusters=k, init=self.get_center())[1]
        clu = KMeans(n_clusters=k, init=self.get_center()).fit(self.data[:, :-2])
        label_cluster = clu.labels_
        for i in range(k):
            self.granular_balls[i] = GranularBall(self.data[label_cluster == i, :])

    def re_division(self, i):
        """
        Data division with the center of the ball.
        :return: a list of new granular balls after divisions.
        """
        k = len(self.granular_balls)
        attributes = list(range(self.data.shape[1] - 2))
        attributes.remove(i)
        clu = KMeans(n_clusters=k, init=self.get_center()[:, attributes], max_iter=1).fit(self.data[:, attributes])
        label_cluster = clu.labels_
        # label_cluster = KMeans(X=self.data[:, attributes], n_clusters=k,
        #                         init=self.get_center()[:, attributes], max_iter=1)[1]
        granular_balls_division = []
        for i in set(label_cluster):
            granular_balls_division.append(GranularBall(self.data[label_cluster == i, :]))
        return granular_balls_division


def get_attribute_reduction(data):
    """
    The main function of attribute reduction.
    :param data: data set
    :return: reduced attribute set
    """
    num, dim = data[:, :-1].shape
    index = np.array(range(num)).reshape(num, 1)  # column of index
    data = np.hstack((data, index))  # Add the index column to the last column of the data

    # step 1.
    # create the list of granular balls
    ballNums = []
    # for i in range(30):
    #     purty=1-0.01*i
    granular_balls = GBList(data)
    granular_balls.init_granular_balls()  # initialize the list
    # ballNums.append(len(granular_balls.granular_balls))
    print(ballNums)
    granular_balls.del_balls(num_data=2)  # delete the ball with 1 (less than 2) sample
    # step 2.
    granular_balls.re_k_means()  # Global k-means clustering as fine tuning.
    granular_balls.del_balls(purity=1)  # delete the ball wh sample

    # step 3.
    attributes_reduction = list(range(data.shape[1] - 2))
    for i in range(data.shape[1] - 2):
        if len(attributes_reduction) <= 1:
            break

        the_remove_i = attributes_reduction.index(i)
        attributes_reduction.remove(i)  # remove the ith attribute
        gb_division = granular_balls.re_division(the_remove_i)  # divide the data with center of granular balls
        purity = [round(ball.purity, 3) for ball in gb_division]  # get the purity of the divided granular balls

        if sum(purity) == len(purity):  # if the ith attribute can be reduced
            # Recreate the new list granular balls with attributes after the reduction
            # step 1.
            granular_balls = GBList(np.hstack((data[:, attributes_reduction], data[:, -2:])))
            granular_balls.init_granular_balls()
            granular_balls.del_balls(num_data=2)

            # step 2.
            granular_balls.re_k_means()
            granular_balls.del_balls(purity=1)
        else:  # If the ith attribute is can't be reduced, then add it back.
            attributes_reduction.append(i)
            attributes_reduction.sort()
    attributes_reduction = attributes_reduction
    return attributes_reduction


def FARNeMF():  # Fast forward attribute reduction algorithm based on classical rough set
    # Step 1:
    # start1=time.process_time()
    red = [-1, -2]
    smp_chk = U1
    C_red = list(C)
    F_pos = 0
    # Step 2:
    while smp_chk.shape[0]:
        temp_POS = []
        temp_ROW = []
        temp_k = 0
        for k in C_red:
            attribute = list(red)
            attribute.append(k)
            DT = U1[:, attribute]
            POS = []
            ROW = []
            for x in smp_chk[:, -1]:
                if get_neighborhood(int(x), DT):
                    POS.append(int(x))
                    ROW.append(np.where(smp_chk[:, -1] == x)[0])

            if len(temp_POS) < len(POS):
                temp_POS = list(POS)
                temp_ROW = list(ROW)
                temp_k = k
        if temp_POS:
            F_pos += len(temp_ROW)
            red.append(temp_k)
            C_red.remove(temp_k)
            smp_chk = np.delete(smp_chk, temp_ROW, axis=0)

        else:
            del red[0]
            del red[0]
            return red, F_pos
    del red[0]
    del red[0]
    # print("dgdgdg", smp_chk)
    return red, F_pos


def RS_Fast1():
    """
    :return:
    """
    # step1、Using the sorted matrix, quickly find the first attribute to be added, and save the remaining sample points, their neighborhoods and distances
    label = WU[:, -1]  # label
    pos = []
    T_len = 0
    R_Dic = []  # Save neighborhood matrix
    R_pos = []  #
    R_Dis = []  # save distance
    arr = [i for i in range(0, numberAttribute - 1)]
    Row = []
    re_arr = 0
    pos_num = 0
    sigema_Sq = np.square(sigema)

    for i in range(0, numberAttribute - 1):
        cmk_chk = WU[:, i]
        chk_Sort = Wsort_U[:, i]  # sort
        l = r = 0  # left and right
        rest = []
        temp_len = 0
        temp_pos = []
        for xj in chk_Sort:
            loaXj = cmk_chk[xj]
            while l < r and cmk_chk[chk_Sort[l]] - loaXj < -sigema:
                l += 1
                rest.pop(0)
            while r < numberSample and cmk_chk[chk_Sort[r]] - loaXj <= sigema:
                rest.append(chk_Sort[r])
                r += 1
            tag1 = label[xj]
            tag2 = True
            for j in range(r - l):
                if label[rest[j]] != tag1:
                    tag2 = False
                    break
            if tag2:
                temp_pos.append(xj)
                temp_len += 1

        if temp_len > T_len:
            re_arr = i
            T_len = temp_len
            pos = temp_pos  #

    R_pos = list(Wsort_U[:, re_arr])
    if T_len:
        arr.remove(re_arr)
        Row.append(re_arr)
        chk_Sort2 = R_pos.copy()
        cl = 0
        pos_num += len(pos)
        for t in range(numberSample):
            if chk_Sort2[t] in pos:
                pos.remove(R_pos[t - cl])
                R_pos.pop(t - cl)
                cl += 1
        l = r = 0
        cmk_chk = U[:, re_arr]
        rest = []
        dist = []
        re_len = len(R_pos)
        for xj in R_pos:
            loaXj = cmk_chk[xj]
            while l < r and cmk_chk[R_pos[l]] - loaXj < -sigema:
                l += 1
                rest.pop(0)
            for w in range(r, re_len):
                d = cmk_chk[R_pos[r]] - loaXj
                if d <= sigema:
                    r += 1
                    rest.append(R_pos[w])
                else:
                    break

            rest1 = copy.deepcopy(rest)
            R_Dic.append(rest1)
            dist = list(np.square(np.array(cmk_chk[rest1]) - loaXj))
            R_Dis.append(dist)
    else:
        return Row, pos_num

    while len(R_Dic) > 0:
        pos = []
        Tr_len = 0
        re_arr = -1
        for i in arr:
            T_len = 0
            T_pos = []
            new_arr = WU[:, [i, -1]]
            for j in range(len(R_pos)):
                loaXj = new_arr[R_pos[j], 0]
                lolab = label[R_pos[j]]
                flag = True
                for ki, k in enumerate(R_Dic[j]):
                    if new_arr[k][1] != lolab and (np.square(new_arr[k][0] - loaXj) + R_Dis[j][ki]) < sigema_Sq:
                        flag = False
                        break
                if flag:
                    T_pos.append(R_pos[j])
                    T_len += 1
            if T_len > Tr_len:
                Tr_len = T_len
                pos = copy.deepcopy(T_pos)
                re_arr = i

        if Tr_len > 0:
            li = 0
            pos_num += len(pos)
            arr.remove(re_arr)
            Row.append(re_arr)
            for i in range(len(R_pos)):
                if R_pos[i - li] in pos:
                    R_Dic.pop(i - li)
                    R_pos.pop(i - li)
                    R_Dis.pop(i - li)
                    li += 1
            UDate = WU[:, re_arr]
            tr = 0
            for r in R_Dic:
                lr = 0
                lo = UDate[R_pos[tr]]
                T_Rs = R_Dis[tr]
                tr += 1
                for j in range(len(r)):
                    T_d = T_Rs[j - lr] + np.square(UDate[r[j - lr]] - lo)
                    if r[j - lr] in pos or T_d > sigema_Sq:
                        r.pop(j - lr)
                        T_Rs.pop(j - lr)
                        lr += 1
                    else:
                        T_Rs[j - lr] = T_d
        else:
            return Row, pos_num
    return Row, pos_num


def RS_Fast():
    """
    :return:
    """
    # step1、Using the sorted matrix, quickly find the first attribute to be added, and save the remaining sample points, their neighborhoods and distances
    label = U[:, -1]  # label
    pos = []
    T_len = 0
    R_Dic = []  # Save neighborhood matrix
    R_pos = []  #
    R_Dis = []  # save distance
    arr = [i for i in range(0, numberAttribute - 1)]
    Row = []
    re_arr = 0
    pos_num = 0
    sigema_Sq = np.square(sigema)

    for i in range(0, numberAttribute - 1):
        cmk_chk = U[:, i]
        chk_Sort = sort_U[:, i]  # sort
        l = r = 0  # left and right
        rest = []
        temp_len = 0
        temp_pos = []
        for xj in chk_Sort:
            loaXj = cmk_chk[xj]
            while l < r and cmk_chk[chk_Sort[l]] - loaXj < -sigema:
                l += 1
                rest.pop(0)
            while r < numberSample and cmk_chk[chk_Sort[r]] - loaXj <= sigema:
                rest.append(chk_Sort[r])
                r += 1
            tag1 = label[xj]
            tag2 = True
            for j in range(r - l):
                if label[rest[j]] != tag1:
                    tag2 = False
                    break
            if tag2:
                temp_pos.append(xj)
                temp_len += 1

        if temp_len > T_len:
            re_arr = i
            T_len = temp_len
            pos = temp_pos  #

    R_pos = list(sort_U[:, re_arr])
    if T_len:
        arr.remove(re_arr)
        Row.append(re_arr)
        chk_Sort2 = R_pos.copy()
        cl = 0
        pos_num += len(pos)
        for t in range(numberSample):
            if chk_Sort2[t] in pos:
                pos.remove(R_pos[t - cl])
                R_pos.pop(t - cl)
                cl += 1
        l = r = 0
        cmk_chk = U[:, re_arr]
        rest = []
        dist = []
        re_len = len(R_pos)
        for xj in R_pos:
            loaXj = cmk_chk[xj]
            while l < r and cmk_chk[R_pos[l]] - loaXj < -sigema:
                l += 1
                rest.pop(0)
            for w in range(r, re_len):
                d = cmk_chk[R_pos[r]] - loaXj
                if d <= sigema:
                    r += 1
                    rest.append(R_pos[w])
                else:
                    break

            rest1 = copy.deepcopy(rest)
            R_Dic.append(rest1)
            dist = list(np.square(np.array(cmk_chk[rest1]) - loaXj))
            R_Dis.append(dist)
    else:
        return Row, pos_num

    while len(R_Dic) > 0:
        pos = []
        Tr_len = 0
        re_arr = -1
        for i in arr:
            T_len = 0
            T_pos = []
            new_arr = U[:, [i, -1]]
            for j in range(len(R_pos)):
                loaXj = new_arr[R_pos[j], 0]
                lolab = label[R_pos[j]]
                flag = True
                for ki, k in enumerate(R_Dic[j]):
                    if new_arr[k][1] != lolab and (np.square(new_arr[k][0] - loaXj) + R_Dis[j][ki]) < sigema_Sq:
                        flag = False
                        break
                if flag:
                    T_pos.append(R_pos[j])
                    T_len += 1
            if T_len > Tr_len:
                Tr_len = T_len
                pos = copy.deepcopy(T_pos)
                re_arr = i

        if Tr_len > 0:
            li = 0
            pos_num += len(pos)
            arr.remove(re_arr)
            Row.append(re_arr)
            for i in range(len(R_pos)):
                if R_pos[i - li] in pos:
                    R_Dic.pop(i - li)
                    R_pos.pop(i - li)
                    R_Dis.pop(i - li)
                    li += 1
            UDate = U[:, re_arr]
            tr = 0
            for r in R_Dic:
                lr = 0
                lo = UDate[R_pos[tr]]
                T_Rs = R_Dis[tr]
                tr += 1
                for j in range(len(r)):
                    T_d = T_Rs[j - lr] + np.square(UDate[r[j - lr]] - lo)
                    if r[j - lr] in pos or T_d > sigema_Sq:
                        r.pop(j - lr)
                        T_Rs.pop(j - lr)
                        lr += 1
                    else:
                        T_Rs[j - lr] = T_d
        else:
            return Row, pos_num
    return Row, pos_num


def get_neighborhood(x,
                     DT):  # If the calculation field is a positive field, return true, otherwise return false, and the judgment of the positive field is different
    Mul_Array = DT[list(np.where(DT[:, 1] != DT[x, 1])[0]), :]
    rlen = len(DT[0])
    loxj = DT[x][2:rlen]
    min1 = np.sqrt(np.sum(np.square(Mul_Array[0][2:rlen] - loxj)))
    for k in range(1, len(Mul_Array)):
        tlen = np.sqrt(np.sum(np.square(Mul_Array[k][2:rlen] - loxj)))
        if tlen < min1:
            min1 = tlen
    if min1 < sigema:
        return False
    else:
        return True


if __name__ == "__main__":
    df = pd.read_csv(r"F:\BaiduNetdiskWorkspace\UCI\letter.csv", header=None)
    datas = df.values
    numberSample1, numberAttribute1 = datas.shape
    sigema = 0.12
    a = [i for i in range(0, numberSample1)]
    with open(r"C:\Users\pc\Desktop\噪声鲁棒及可分类邻域粗糙集 - 副本\结果\letter.csv", 'a', newline='', encoding='utf-8') as jg:
        writ = csv.writer(jg)
        writ.writerow(["samplesize", "FAR", "F-FAR", "WNRS", "F_WNRS", "GBNRS"])
        for i in range(1, 11):
            numf = int(i * 0.1 * numberSample1)
            print("samplesize：", numf)
            randint = random.sample(a, numf)
            data = datas[randint, :]
            numberSample, numberAttribute = data.shape
            minMax = MinMaxScaler()
            U = np.hstack((minMax.fit_transform(data[:, 1:]), data[:, 0].reshape(numberSample, 1)))
            Ud = np.hstack((data[:, 0].reshape(numberSample, 1), minMax.fit_transform(data[:, 1:])))
            C = list(np.arange(0, numberAttribute - 1))
            D = list(set(U[:, -1]))
            condition = U[:, :-1]
            decision = U[:, -1]
            weight = Weight(condition, decision, 1)
            print("weight:", weight)
            weight.append(1)
            WU = U * weight
            Wsort_U = np.argsort(WU[:, 0:-1], axis=0)
            index = np.array(range(0, numberSample)).reshape(numberSample, 1)
            sort_U = np.argsort(U[:, 0:-1], axis=0)
            U1 = np.hstack((U, index))

            # FARNEMF
            start = time.process_time()
            FA_Red = FARNeMF()
            end = time.process_time()
            FAtime = end - start

            print("1", FA_Red)

            # FNCF-FAR
            start = time.process_time()
            Row, R_posnum = RS_Fast()
            end = time.process_time()
            RStime = end - start
            print(2, Row)

            # WNRS

            start = time.process_time()
            wred = wnrsreduction(Ud, sigema, 1)
            print(wred, "wrd")
            end = time.process_time()
            WNtime = end - start

            # F_WNRS
            start = time.process_time()
            F_W_Red = RS_Fast1()
            print(3, F_W_Red)
            end = time.process_time()
            FWNtime = end - start

            # GBNRS
            start = time.process_time()
            GBred = get_attribute_reduction(U)
            print(4, GBred)
            end = time.process_time()
            GBtime = end - start
            writ.writerow([numf, FAtime, RStime, WNtime, FWNtime, GBtime])
