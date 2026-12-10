import matplotlib.pyplot as plt
import numpy as np
import time
from SMO import SMO
from warnings import filterwarnings
from sklearn.svm import SVC
from sklearn.cluster import k_means
from sklearn.cluster import KMeans
from tools.gen_ball import gen_balls
from tools.devitedata import Dive_Data
from tools.addNoisy import recreat_data


filterwarnings('ignore')
np.set_printoptions(suppress=True)

'''tolist()把numpy数组转化为列表, array 模块就是数组,可以存放放一组相同类型的数字'''



def getacc(data, w, b):
    TP = 0
    FP= 0
    TN =0
    FN =0
    for i, v in enumerate(
            data):  ### seq = ['one', 'two', 'three']>>> for i, element in enumerate(seq):...     print i, element: 0 one, 1  two, 2 three
        val = np.sum(w * np.array(v[0:-1])) + b
        if v[-1] > 0.1 and val > 0:
            TP += 1
        if v[-1] > 0.1 and val < 0:
            FN += 1
        if v[-1] < 0.1 and val < 0:
            TN += 1
        if v[-1] < 0.1 and val > 0:
            FP += 1
    acc = (TP+TN)/(TP + FP + TN + FN + 0.0000001)#准确率
    recall = TP/(TP + FN + 0.0000001)#召回率
    precision = TP/(TP + FP + 0.0000001) # 精确率
    F_score = (2 * precision * recall)/(precision + recall + 0.0000001)
    return acc, recall, precision, F_score

def calc_acc(y, y_hat):
    idx = np.where(y_hat == 1)
    TP = np.sum(y_hat[idx] == y[idx])
    idx = np.where(y_hat == -1)
    TN = np.sum(y_hat[idx] == y[idx])
    return float(TP + TN) / len(y)



def ball_membership(datab):#Membership degree
    # print(datab)
    da1 = 0
    da2 = 0
    ar1 = []
    ar2 = []
    Fdata = []
    data_center = []
    sum1 = 0
    sum2 = 0
    for data in datab:#Extract the center of the particle ball
        data_center.append(data[0])
    for dd in datab:
        if dd[-1] == 1:
           da1 += np.array(dd[0])
           sum1 += 1
        else:  # Membership degree of negative class label
           da2 += np.array(dd[0])
           sum2 += 1
    if sum1 > 0:
       center1 = da1 / sum1
    else:
        center1 = 0
    if sum2 > 0:
       center2 = da2 / sum2
    else:
        center2 = 0
    #print(center1, center2)
    for dat in datab:
        if dat[-1] == 1:
            dist = np.sqrt(sum(np.power((dat[0] - center1), 2)))
            ar1.append(dist)
        else:
            dist = np.sqrt(sum(np.power((dat[0] - center2), 2)))
            ar2.append(dist)
    if len(ar1) > 0:
       r1 = max(ar1)
    else:
        r1 = 0
    if len(ar2) > 0:
        r2 = max(ar2)
    else:
        r2 = 0
    #print(r1, r2)
    for d in datab:
        if d[-1] == 1:
            mu = 1 - np.sqrt(sum(np.power((d[0] - center1), 2))) / (r1 + 0.00001)
            d[0] = mu
        else:  # Membership degree of negative class label
            mu1 = 1 - np.sqrt(sum(np.power((d[0] - center2), 2))) / (r2 + 0.00001)
            d[0] = mu1
            d[-1] = -1
    for i in range(len(datab)):
        Fdata.append([data_center[i], datab[i][1], datab[i][0], datab[i][-1]])
    return Fdata

def distances(data, p):
    # print(data, p)
    return ((data - p) ** 2).sum(axis=0) ** 0.5
def get_label_and_purity(data):

    num = data.shape[0]
    num_positive = sum(data[:, 0] == 1)  # 正类数
    num_negative = sum(data[:, 0] == 0)  # 负类数
    purity = max(num_positive, num_negative) / num if num else 1.0
    if num_positive >= num_negative:
        label = 1
    else:
        label = -1
    return label, purity
def split_ball(data, splitting_method):
    # 临时去除数据标签
    data = np.array(data)
    data = np.array(data)
    data_no_label = data[:, 1:]
    # k = len(np.unique(data[:, 0]))
    if splitting_method == 'k-means':
        # X: 数据; n_clusters: K的值; random_state: 随机状态（为了保证程序每次运行都分割一样的训练集和测试集）
        # 初始中心选取默认采用Kmeans++, 选取思想是聚类中心互相离得越远越好
        label_cluster = k_means(X=data_no_label, n_clusters=2, random_state=5)[1]  # 返回划分后的聚类标签，顺序和原始输入数据顺序一致
    elif splitting_method == 'center_split':
        # 采用正、负类中心直接划分
        p_left = data[data[:, 0] == 1, 1:].mean(0)
        p_right = data[data[:, 0] == 0, 1:].mean(0)
        distances_to_p_left = distances(data_no_label, p_left)
        distances_to_p_right = distances(data_no_label, p_right)
        relative_distances = distances_to_p_left - distances_to_p_right
        label_cluster = np.array(list(map(lambda x: 0 if x <= 0 else 1, relative_distances)))
    elif splitting_method == 'center_means':
        # 采用正负类中心作为 2-means 的初始中心点
        p_left = data[data[:, 0] == 1, 1:].mean(0)
        p_right = data[data[:, 0] == 0, 1:].mean(0)
        centers = np.vstack([p_left, p_right])
        label_cluster = k_means(X=data_no_label, n_clusters=2, init=centers, n_init=1)[1]
    else:
        return data
    # 根据聚类标签，将原始输入数据划分为两簇，即为两个粒球
    ball1 = data[label_cluster == 0, :]
    ball2 = data[label_cluster == 1, :]
    return [ball1, ball2]




def calculate_center_and_radius(granular_ball):
    # print(granular_ball)
    data_no_label = granular_ball[:, 1:]
    center = data_no_label.mean(0)  # 平均中心
    # 将半径r定义为平均距离而不是最大或最小距离的主要原因是，颗粒球的大小不容易受到离群样本的影响。
    radius = np.mean((((data_no_label - center) ** 2).sum(axis=1) ** 0.5))  # 所有数据距离平均中心的平均距离
    return center, radius
#去重叠
def isOverlap(gb_list):
    new_balls_data = []  # 把每个球里的数据点进行变换：1.把标签为-1改为0. 2 把标签列换到第一列，删除索引列
    for ball_data in gb_list:
        new_ball_data = []
        for point_data in ball_data:
            if point_data[-2] == -1:
                point_data[-2] = 0
            new_ball_data.append([point_data[-2]] + point_data[0:-2].tolist())
        new_balls_data.append(new_ball_data)
    gb_list = new_balls_data
    while True:
        gb_list_new = []
        ball_number_1 = len(gb_list)
        center_radius = []
        gb_overlap = []
        for gb in gb_list:#求解每个球的标签半径中心
            gb = np.array(gb)
            # if len(gb) == 0: continue
            label = get_label_and_purity(gb)[0]
            center, radius = calculate_center_and_radius(gb)
            # center = center.tolist()
            center_radius.append([center, radius, label])
        for i, r1 in enumerate(center_radius):  # 判断是否存在异类重叠，针对每一个粒球进行遍历是否异类球重叠，
            Flag = True
            for j, r2 in enumerate(center_radius):  # 遍历整个集合，但是只对第一层循环的数据集进行操作即gb_list[i]，避免出现重复增加重叠球的情况
                # print(r1,r2)
                if r1[2] != r2[2]:
                    if distances(r1[0], r2[0]) < r1[1] + r2[1]:
                        gb_overlap.append(gb_list[i])  # 将重叠的粒球存储到gb_overlap中
                        Flag = False
                        break
            if Flag:
                gb_list_new.append(gb_list[i])  # 不重叠的球保存在gb_list_new

        if len(gb_overlap) == 0:  # 若无重叠球，则停止进行输出
            ball_number_2 = len(gb_list)
            if ball_number_1 == ball_number_2:
                return gb_list
        for gb in gb_overlap:  # 对重写求进行分裂，将分裂的球增加到gb_list_new中
            if len(gb) == 1:  # 球的个数要大于1才能进行分裂
                gb_list_new.append(gb)
                continue
            gb_list_new.extend(split_ball(gb, 'k-means'))
        # gb_list = numpy.array(gb_list_new, dtype=object)
        gb_list = gb_list_new  # 将去重叠后的所有球都赋值给gb_list进行第二轮是否分裂后仍然存在异类球重叠

def plot_gb(granular_ball_list, plt_type=0):
    color = {0: 'r', 1: 'k'}
    plt.figure(figsize=(5, 4))
    plt.axis([0, 1.2,0, 1])
    ball_num_str = str(len(granular_ball_list))
    for granular_ball in granular_ball_list:
        label, p = get_label_and_purity(granular_ball)
        center, radius = calculate_center_and_radius(granular_ball)

        if plt_type == 0:
            data0 = granular_ball[granular_ball[:, 0] == 0]
            data1 = granular_ball[granular_ball[:, 0] == 1]
            plt.plot(data0[:, 1], data0[:, 2], '.', color=color[0], markersize=5)
            plt.plot(data1[:, 1], data1[:, 2], '.', color=color[1], markersize=5)

        if plt_type == 0 or plt_type == 1:
            theta = np.arange(0, 2 * np.pi, 0.01)
            x = center[0] + radius * np.cos(theta)
            y = center[1] + radius * np.sin(theta)
            plt.plot(x, y, color[label], linewidth=0.8)

        plt.plot(center[0], center[1], 'x' if plt_type == 0 else '.', color=color[label])

    plt.show()


def main(C=1.0, kernel_type='gaussian', epsilon=0.001):
    datae = ["fourclass"]#,t titanicfourclass
    for i in range(len(datae)):
        urlz = r"E:\lianxiaoyu\UCI\\" + datae[i] + ".csv"
        name = datae[i]
        nor = True  # 是否归一化
        pr = 0.2 #训练集的比例
        for j in range(0, 1):  # 噪声率
            T_Li_SVM = 0
            T_Li_recall = 0
            time_best2 = 0
            Sum_acc = 0
            Sum_recall = 0
            Sum_precision = 0
            Sum_F_score = 0
            Li_SVM_acc = 0
            T_Li_SVM_acc = 0
            T_Li_precision = 0
            T_Li_F_score = 0
            time_best = 0
            precision_test = 0
            F_score_test = 0
            time_sum = 0
            Noisy = 0.05 * j
            for k in range(1):  # 运行4次取最大
                train, test = Dive_Data(urlz, nor, pr)
                train = np.array(train)
                test = np.array(test)
                test = np.array(test)
                N_data = recreat_data(train, Noisy)
                print("数据集个数",len(N_data))
                N_data = np.array(N_data)
                pur = 0
                for l in range(0, 21):  # 纯度
                    pur = 1 - 0.015 * l
                    datab,d = gen_balls(N_data, pur=pur, delbals=0)  # generate balls  num
                    print("粒球数量：", len(datab))
                    #异类去重叠
                    datab = isOverlap(d)
                    print("len(datab)",len(datab))
                    # print("N_data1", N_data1)
                    # plot_gb(datab)len()
                    datae = []
                    for i in range(len(datab)):
                        datab[i] = np.array(datab[i])
                        center, radius = calculate_center_and_radius(datab[i])
                        label, purity = get_label_and_purity(datab[i])
                        datae.append([center, radius, label])
                    datab = datae
                    # 计算球的隶属度
                    ball_mu = ball_membership(datab)
                    datab = ball_mu
                    print("粒球数量：", len(datab))
                    if len(datab) >= 2:
                        # print('len(datab)*********',datab)
                        X = []
                        R = []
                        me = []
                        y = []
                        for ii in datab:
                            X.append(ii[0])
                            R.append(ii[1])
                            me.append(ii[-2])
                            y.append(ii[-1])
                            # Initialize model
                        X = np.array(X)
                        R = np.array(R)
                        # R = np.zeros(len(datab))
                        me = np.array(me)
                        y = np.array(y)
                        time_start = time.time()  # 记录开始时间
                        model = SMO(kernel_type=kernel_type, C=C, me=me, epsilon=epsilon)
                        support_vectors, iterations = model.fit(X, R, y)
                        # sv_count = support_vectors.shape[0]
                        acc_train, recall_train, precision_train, F_score_train = getacc(train, model.w, model.b)
                        acc_test, recall_test, precision_test, F_score_test = getacc(test, model.w, model.b)
                        time_end = time.time()  # 记录结束时间
                        time_sum = time_end - time_start  # 计算的时间差为程序的执行时间，单位为秒/s
                    else:
                        acc_train = 0
                        acc_test = 0
                        recall_test = 0
                    if acc_train > T_Li_SVM_acc:
                        T_Li_SVM_acc = acc_train
                        T_Li_SVM = acc_test
                        T_Li_recall = recall_test
                        T_Li_precision = precision_test
                        T_Li_F_score = F_score_test
                        time_best = time_sum
                    print("T_Li_SVM_acc", T_Li_SVM_acc, T_Li_SVM, T_Li_recall, T_Li_precision, T_Li_F_score, time_best)
                # 取最大值
                if T_Li_SVM > Li_SVM_acc:
                    Li_SVM_acc = T_Li_SVM
                    Li_SVM_recall = T_Li_recall
                    Li_SVM_precision = T_Li_precision
                    Li_SVM_F_score = T_Li_F_score
                    time_best1 = time_best
                    # 取平均值
                Sum_acc += T_Li_SVM
                Sum_recall += T_Li_recall
                Sum_precision += T_Li_precision
                Sum_F_score += T_Li_F_score
                time_best2 += time_best
            print(name, "noisy", str(Noisy), "maxtime_best:", time_best1)
            print(name, "noisy", str(Noisy), "maxaccuracy:", Li_SVM_acc)
            print(name, "noisy", str(Noisy), "maxrecall:", Li_SVM_recall)
            print(name, "noisy", str(Noisy), "maxprecision:", Li_SVM_precision)
            print(name, "noisy", str(Noisy), "maxF_score:", Li_SVM_F_score)
            print(name, "noisy", str(Noisy), "avgaccuracy:", Sum_acc / 4)
            print(name, "noisy", str(Noisy), "avgrecall:", Sum_recall / 4)
            print(name, "noisy", str(Noisy), "avgprecision:", Sum_precision / 4)
            print(name, "noisy", str(Noisy), "avgF_score:", Sum_F_score / 4)
            print(name, "noisy", str(Noisy), "avgtime_best:", time_best2 / 4)

if __name__ == '__main__':
    kernel_type = 'linear'
    C = 1
    epsilon = 0.0001
    main(kernel_type=kernel_type, C=C, epsilon=epsilon)