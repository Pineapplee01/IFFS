import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from collections import Counter
import warnings
import time
warnings.filterwarnings("ignore")  # 忽略警告
np.set_printoptions(suppress=True)
np.set_printoptions(threshold=np.inf)
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score
warnings.filterwarnings("ignore")
np.set_printoptions(suppress=True)
def rough_set(data,c):
    samples_num, Attribute_num = data[:, :-2].shape
    Attribute_list=[i for i in range(Attribute_num)]
    all_posc=[]
    posc_dict={}
    samples_dict={}
    sample_ne={}
    Attribute_dict={}
    dataset = data[data[:, 0].argsort()]
    for i in range(len(dataset)):
        ne=[]
        samples_dict[dataset[i,-1]]=dataset[i,:]
        if i==0:
            for j in range(i,len(dataset)):
                if abs(dataset[i,0]-dataset[j,0])<=c:
                    ne.append(dataset[j,:])
                else:
                    break
        elif i==len(dataset)-1:
            for j in range(len(dataset)-1,-1,-1):
                if abs(dataset[i,0]-dataset[j,0])<=c:
                    ne.append(dataset[j,:])
                else:
                    break
        else:
            for j in range(i,-1,-1):
                if abs(dataset[i,0]-dataset[j,0])<=c:
                    ne.append(dataset[j,:])
                else:
                    break
            for j in range(i+1,len(dataset)):
                if abs(dataset[i,0]-dataset[j,0])<=c:
                    ne.append(dataset[j,:])
                else:
                    break
        if len(set(np.array(ne)[:,-2]))==1:
            all_posc.append(dataset[i,-1])
        else:
            sample_ne[dataset[i,-1]]=np.array(ne)
    posc_dict[0]=all_posc.copy()
    Attribute_dict[0]=sample_ne
    new_data=sample_ne
    Attribute=[0]
    for i in Attribute_list[1:]:
        re_sample_ne={}
        Attribute.append(i)
        for j in new_data.keys():
            values=new_data[j][np.sum((new_data[j][:,Attribute]-samples_dict[j][Attribute])**2,axis=1)<=(c**2),:]
            if len(set(values[:, -2])) == 1:
                all_posc.append(j)
            else:
                re_sample_ne[j]=values
        Attribute_dict[i]=re_sample_ne
        new_data=re_sample_ne
        posc_dict[i] = all_posc.copy()
    re=[]
    for k in Attribute_list:
        posc = []
        if k==0:
            sample_ne = {}
            dataset = data[data[:, 1].argsort()]
            for i in range(len(dataset)):
                new_ne = []
                if i == 0:
                    for j in range(i, len(dataset)):
                        if abs(dataset[i, 1] - dataset[j, 1]) <= c:
                            new_ne.append(dataset[j, :])
                        else:
                            break
                elif i == len(dataset) - 1:
                    for j in range(len(dataset) - 1, -1, -1):
                        if abs(dataset[i, 1] - dataset[j, 1]) <= c:
                            new_ne.append(dataset[j, :])
                        else:
                            break
                else:
                    for j in range(i, -1, -1):
                        if abs(dataset[i, 1] - dataset[j, 1]) <= c:
                            new_ne.append(dataset[j, :])
                        else:
                            break
                    for j in range(i + 1, len(dataset)):
                        if abs(dataset[i, 1] - dataset[j, 1]) <= c:
                            new_ne.append(dataset[j, :])
                        else:
                            break
                if len(set(np.array(new_ne)[:, -2])) == 1:
                    posc.append(dataset[i, -1])
                else:
                    sample_ne[dataset[i, -1]] = np.array(new_ne)
            new_data = sample_ne
            Attribute = [1]
            for i in Attribute_list[2:]:
                re_sample_ne = {}
                Attribute.append(i)
                for j in new_data.keys():
                    values = new_data[j][
                             np.sum((new_data[j][:, Attribute] - np.ones([len(new_data[j]), 1])*samples_dict[j][Attribute]) ** 2, axis=1) <= (
                                         c ** 2), :]
                    if len(set(values[:, -2])) == 1:
                        posc.append(j)
                    else:
                        re_sample_ne[j] = values
                new_data = re_sample_ne
            # print(Attribute)
            # print(len(posc))
        else:
            posc=posc_dict[k-1]
            new_data = Attribute_dict[k-1]
            Attribute = [i for i in range(0,k)]
            for i in Attribute_list[k+1:]:
                re_sample_ne = {}
                Attribute.append(i)
                for j in new_data.keys():
                    values = new_data[j][
                             np.sum((new_data[j][:, Attribute] - samples_dict[j][Attribute]) ** 2, axis=1) <= (
                                     c ** 2), :]
                    if len(set(values[:, -2])) == 1:
                        posc.append(j)
                    else:
                        re_sample_ne[j] = values
                new_data = re_sample_ne
        if len(all_posc)!=len(posc):
            re.append(k)
    return re

def Neighborhood_relationship(re, data, c):
    # print(len(data))
    C = [i for i in range(len(data[0, :-2]))]
    CC = sorted(list(set(C).difference(set(re))))
    Attribute = []
    if len(re)!=0:
        all_posc = []
        samples_dict = {}
        sample_ne = {}
        dataset = data[data[:, re[0]].argsort()]
        for i in range(len(dataset)):
            ne = []
            samples_dict[dataset[i, -1]] = dataset[i, :]
            if i == 0:
                for j in range(i, len(dataset)):
                    if abs(dataset[i, re[0]] - dataset[j, re[0]]) <= c:
                        ne.append(dataset[j, :])
                    else:
                        break
            elif i == len(dataset) - 1:
                for j in range(len(dataset) - 1, -1, -1):
                    if abs(dataset[i, re[0]] - dataset[j, re[0]]) <= c:
                        ne.append(dataset[j, :])
                    else:
                        break
            else:
                for j in range(i, -1, -1):
                    if abs(dataset[i, re[0]] - dataset[j, re[0]]) <= c:
                        ne.append(dataset[j, :])
                    else:
                        break
                for j in range(i + 1, len(dataset)):
                    if abs(dataset[i, re[0]] - dataset[j, re[0]]) <= c:
                        ne.append(dataset[j, :])
                    else:
                        break
            if len(set(np.array(ne)[:, -2])) == 1:
                all_posc.append(dataset[i, -1])
            else:
                sample_ne[dataset[i, -1]] = np.array(ne)
        new_data = sample_ne
        # print(len(all_posc))
        # print(len(new_data))
        Attribute.append(re[0])
        for i in re[1:]:
            re_sample_ne = {}
            Attribute.append(i)
            for j in new_data.keys():
                values = new_data[j][
                         np.sum((new_data[j][:, Attribute] - samples_dict[j][Attribute]) ** 2, axis=1) <= (c ** 2), :]
                if len(set(values[:, -2])) == 1:
                    all_posc.append(j)
                else:
                    re_sample_ne[j] = values
            # Attribute_dict[i] = re_sample_ne
            # print(len(all_posc))
            new_data = re_sample_ne
            # print(len(new_data))
            # posc_dict[i] = all_posc.copy()
        # print(len(all_posc))
        while len(all_posc)!=len(data) or len(Attribute)!=len(data[0,:])-2:
            max_Attribute = -1
            max_pos = []
            max_sample_ne={}
            for i in CC:
                posc=[]
                re_sample_ne = {}
                Attribute.append(i)
                for j in new_data.keys():
                    values = new_data[j][
                             np.sum((new_data[j][:, Attribute] - samples_dict[j][Attribute]) ** 2, axis=1) <= (c ** 2),
                             :]
                    if len(set(values[:, -2])) == 1:
                        posc.append(j)
                    else:
                        re_sample_ne[j] = values
                # print(i, len(posc))
                if len(max_pos)<len(posc):
                    max_pos=posc
                    max_Attribute=i
                    max_sample_ne=re_sample_ne
                Attribute.pop()
            if len(max_pos)==0:
                break
            else:
                # print("max",max_Attribute,len(max_pos))
                Attribute.append(max_Attribute)
                all_posc.extend(max_pos)
                new_data=max_sample_ne
                # print("len",len(new_data))
                CC.remove(max_Attribute)
                # print(Attribute)
    else:
        samples_dict = {}
        max_Attribute = -1
        max_pos = []
        max_sample_ne = {}
        for k in CC:
            sample_ne = {}
            posc=[]
            dataset = data[data[:, k].argsort()]
            for i in range(len(dataset)):
                ne = []
                samples_dict[dataset[i, -1]] = dataset[i, :]
                if i == 0:
                    for j in range(i, len(dataset)):
                        if abs(dataset[i, k] - dataset[j, k]) <= c:
                            ne.append(dataset[j, :])
                        else:
                            break
                elif i == len(dataset) - 1:
                    for j in range(len(dataset) - 1, -1, -1):
                        if abs(dataset[i, k] - dataset[j, k]) <= c:
                            ne.append(dataset[j, :])
                        else:
                            break
                else:
                    for j in range(i, -1, -1):
                        if abs(dataset[i, k] - dataset[j, k]) <= c:
                            ne.append(dataset[j, :])
                        else:
                            break
                    for j in range(i + 1, len(dataset)):
                        if abs(dataset[i, k] - dataset[j, k]) <= c:
                            ne.append(dataset[j, :])
                        else:
                            break
                if len(set(np.array(ne)[:, -2])) == 1:
                    posc.append(dataset[i, -1])
                else:
                    sample_ne[dataset[i, -1]] = np.array(ne)
            # print(k, len(posc))
            if len(posc)>len(max_pos):
                max_pos=posc
                max_sample_ne=sample_ne
                max_Attribute=k

        if len(max_pos)==0:
            return  []
        # print("max",max_Attribute, len(max_pos))
        Attribute.append(max_Attribute)
        new_data = max_sample_ne
        # print(1111, len(new_data))
        all_posc=max_pos
        CC.remove(max_Attribute)
        # print(Attribute)

        # for i in CC:
        #     re_sample_ne = {}
        #     Attribute.append(i)
        #     for j in new_data.keys():
        #         values = new_data[j][
        #                  np.sum((new_data[j][:, Attribute] - samples_dict[j][Attribute]) ** 2, axis=1) <= (c ** 2), :]
        #         if len(set(values[:, -2])) == 1:
        #             all_posc.append(j)
        #         else:
        #             re_sample_ne[j] = values
        #     # Attribute_dict[i] = re_sample_ne
        #     new_data = re_sample_ne
        while len(all_posc) != len(data) or len(Attribute) != len(data[0, :]) - 2:
            max_Attribute = -1
            max_pos = []
            max_sample_ne = {}
            for i in CC:
                posc = []
                re_sample_ne = {}
                Attribute.append(i)
                for j in new_data.keys():
                    values = new_data[j][
                             np.sum((new_data[j][:, Attribute] - samples_dict[j][Attribute]) ** 2, axis=1) <= (c ** 2),
                             :]
                    if len(set(values[:, -2])) == 1:
                        posc.append(j)
                    else:
                        re_sample_ne[j] = values
                # print(i, len(posc))
                if len(max_pos) < len(posc):
                    max_pos = posc
                    max_Attribute = i
                    max_sample_ne = re_sample_ne
                Attribute.pop()
            if len(max_pos) == 0:
                break
            else:
                # print("max",max_Attribute, len(max_pos))
                Attribute.append(max_Attribute)
                all_posc.extend(max_pos)
                new_data = max_sample_ne
                CC.remove(max_Attribute)
                # print(Attribute)
                # if max_Attribute==4:
                #     print(len(max_pos))
                #     for i in new_data:
                #         print(set(new_data[i][:,-2]))
                #     break
    # print(sorted(Attribute))
    return sorted(Attribute)
def mean_std(a):
    # 计算一维数组的均值和标准差
    a = np.array(a)
    std = np.sqrt(((a - np.mean(a)) ** 2).sum() / (a.size - 1))
    return a.mean(), std



    # if len(new_data) != 0:
    #     init_list = [new_data]
    #     for i in Attribute_list:
    #         re_list[i] = init_list
    #         re_init_list = []
    #         for dataset in init_list:
    #             dict = {}
    #             dataset = dataset[dataset[:, i].argsort()]
    #             for j in set(dataset[:, i]):
    #                 dict[j] = []
    #             for sample in dataset:
    #                 dict[sample[i]].append(sample)
    #             for values in dict.values():
    #                 if len(set(np.array(values)[:, -2])) != 1:
    #                     re_init_list.append(np.array(values))
    #         init_list = re_init_list
    #     for i in init_list:
    #         all_bor.extend(i[:,-1])
    # for k in Attribute_list:
    #     re_bor=[]
    #     init_list =re_list[k]
    #     for i in Attribute_list[k+1:]:
    #         re_init_list = []
    #         for dataset in init_list:
    #             dict = {}
    #             dataset = dataset[dataset[:, i].argsort()]
    #             for j in set(dataset[:, i]):
    #                 dict[j] = []
    #             for sample in dataset:
    #                 dict[sample[i]].append(sample)
    #             for values in dict.values():
    #                 if len(set(np.array(values)[:, -2])) != 1:
    #                     re_init_list.append(np.array(values))
    #         init_list = re_init_list
    #     for i in init_list:
    #         re_bor.extend(i[:,-1])
    #     if sorted(re_bor)!=sorted(all_bor):
    #         re_attribute.append(k)
    # return re_attribute
# keys = ['zoo']
def Get_Posc(data,alldata, c):
    POSc = []
    numberSample, numberAttribute = alldata.shape  #numberSample, numberAttribute分别表示数据集的行数和列数                       #所以总列数加一
    num,attr=data.shape
    for i in range(num):
        current_data =data[i, -1]   #当前被比较的行的序号数
        current_label = data[i, -2]    #当前被比较的行的标签（标签在数据集的倒数第二列）
        Mul_Array = np.delete(alldata, current_data, axis=0)  #删除需要做比较的行
        # dis = np.max(np.abs(np.ones([numberSample - 1, 1]) * data[i, 0:numberAttribute - 2] - Mul_Array[:,
        #                                                                                 0:numberAttribute - 2]), 1)
        # dis=np.sum((np.ones([numberSample - 1, 1]) * data[i, 0:numberAttribute - 2] - Mul_Array[:,
        #                                                                                  0:numberAttribute - 2])**2,axis=1)
        dis = np.sum((Mul_Array[:, 0:numberAttribute - 2] - data[i, 0:numberAttribute - 2]) ** 2, axis=1)
        # print(dis1==dis)
        Neighborhood_object = [current_data]  #存放cre_attribute的邻域的数据的序号
        object = [current_label]   #存放index_attribute领域的数据的标签
        object.extend(list(Mul_Array[list(np.where(dis <=c**2)[0]), -2]))  #将符合条件的数据的标签存入列表（标签在数据集的倒数第二列）
        if len(set(object)) == 1:  #同一邻域域中所有数据标签一致
            POSc.append(Neighborhood_object[0])
    return sorted(set(POSc))
# keys = ['credit', 'heart1', 'hepatitis', 'horse', 'iono',
#                 'wdbc', 'zoo']
keys = ['lymphography']
# keys = ['hepatitis', 'iono',
#                 'wdbc', 'zoo']
# keys = ['anneal', 'credit', 'german','heart1', 'hepatitis', 'horse', 'iono',
#                 'wdbc','wine','lymphography', 'zoo']
classifiers = ['BP', 'KNN', 'SVM', 'CART', 'LR', 'xgboost','GBDT','lightgbm']

for d in range(len(keys)):
    print(keys[d])
    df = pd.read_csv("C:\\Users\\lwh\\Desktop\\SNR\\dataset\\" + keys[d] + ".csv", header=None)
    data = df.values
    numberSample, numberAttribute = data.shape
    # print(numberSample)
    minMax = MinMaxScaler()  # 将数据进行归一化
    data = np.hstack((minMax.fit_transform(data[:, 1:]), data[:, 0].reshape(numberSample, 1)))
    num, dim = data[:, :-1].shape
    index = np.array(range(0, num)).reshape(num, 1)  # 索引列
    data = np.hstack((data, index))  # 加上索引列

    if keys[d] == 'anneal':
        i = 100
        while i < 701:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.16)
            rea = Neighborhood_relationship(re, dataset, 0.16)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 100
        start = time.clock()
        re = rough_set(data, 0.16)
        rea = Neighborhood_relationship(re, data, 0.16)
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)
        # start = time.clock()
        # relative_attributes_reduction1(data, 0.25)# iono 0.03 glass 0.02 wine 0.14 \Sonar 0.1 pima 0.01 wdbc 0.13
        # # get_attribute_reduction(dataset)
        # end = time.clock()
        # print("对象个数", len(data), "运行时间", end-start)
    if keys[d] == 'credit':
        i = 69
        while i < 691:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.16)
            rea = Neighborhood_relationship(re, dataset, 0.16)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 69
        # start = time.clock()
        # re = rough_1(data, data, Equivalence_class)
        # end = time.clock()
        # print("对象个数", len(data), "运行时间", end - start)
        # print(re)
    if keys[d] == 'heart1':
        i = 27
        while i < 271:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.19)
            rea = Neighborhood_relationship(re,dataset, 0.19)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 27
        # start = time.clock()
        # re = rough_1(data, data, Equivalence_class)
        # end = time.clock()
        # print("对象个数", len(data), "运行时间", end - start)
        # print(re)
    if keys[d] == 'hepatitis':
        i = 15
        while i < 151:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.25)
            print(re)
            rea = Neighborhood_relationship(re,dataset, 0.25)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 10
        start = time.clock()
        re = rough_set(data, 0.25)
        print(re)
        rea = Neighborhood_relationship(re, data, 0.25)  # 0.32
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)
    if keys[d] == 'horse':
        i = 36
        while i < 361:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.19)
            rea = Neighborhood_relationship(re,dataset, 0.19)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 36
        start = time.clock()
        re = rough_set(data, 0.19)
        rea = Neighborhood_relationship(re, data, 0.19)
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)
    if keys[d] == 'iono':
        i = 35
        while i < 351:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.22)
            print(re)
            rea = Neighborhood_relationship(re,dataset, 0.22)
            end = time.clock()
            # print("对象个数", i, "运行时间", end - start)
            print(end-start)
            i = i + 35
        # start = time.clock()
        # re = rough_1(data, data, Equivalence_class)
        # end = time.clock()
        # print("对象个数", len(data), "运行时间", end - start)
        # print(re)
    if keys[d] == 'wdbc':
        i = 56
        while i < 561:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.19)
            rea = Neighborhood_relationship(re,dataset, 0.19)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 56
        start = time.clock()
        re = rough_set(data, 0.19)
        rea = Neighborhood_relationship(re,data, 0.19)
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)
    if keys[d] == 'zoo':
        i = 10
        while i < 101:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.16)
            rea = Neighborhood_relationship(re,dataset, 0.16)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 10
    if keys[d] == 'german':
        i = 100
        while i < 1001:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.16)
            rea = Neighborhood_relationship(re, dataset, 0.16)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 100
    if keys[d] == 'wine':
        i = 17
        while i < 171:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.37)
            # print(re)
            rea = Neighborhood_relationship(re, dataset, 0.37)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 17
        start = time.clock()
        re = rough_set(data, 0.37)
        # print(re)
        rea = Neighborhood_relationship(re, data, 0.37)
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)
    if keys[d] == 'lymphography':
        i = 14
        while i < 140:
            dataset = data[0:i, :]
            start = time.clock()
            re = rough_set(dataset, 0.37)
            print(re)
            rea = Neighborhood_relationship(re, dataset, 0.37)
            end = time.clock()
            print("对象个数", i, "运行时间", end - start)
            i = i + 14
        start = time.clock()
        re = rough_set(data, 0.37)
        rea = Neighborhood_relationship(re, data, 0.37)
        end = time.clock()
        print("对象个数", len(data), "运行时间", end - start)



