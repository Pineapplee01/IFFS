#  Adjacency matrix of NSI before and after acceleration by using FNC

import csv
import time
import numpy as np
import pandas as pd

""" 
before acceleration
"""


def relation_h(data, beta):
    numSam, numAttr = data.shape
    relation = np.empty((numAttr - 1), dtype=object)
    for i in range(numAttr - 1):
        relation[i] = np.zeros((numSam, numSam))
    for k in range(numAttr - 1):
        for i in range(numSam - 1):
            for j in range(i + 1, numSam):
                # relation[k][i,j]=abs(data[i,k]-data[j,k]) # L∞-norm
                relation[k][i, j] = np.square((data[i, k] - data[j, k]))  # L2-norm
        relation[k] = relation[k] + relation[k].T
        relation[k] = relation[k] < beta
    print("前", relation)


""" 
after acceleration
"""


def speedrelation_h(data, beta, sort_U):
    numSam, numAttr = data.shape
    relation = np.empty((numAttr - 1), dtype=object)
    for i in range(numAttr - 1):
        relation[i] = np.zeros((numSam, numSam))
    for i in range(numAttr - 1):
        cmk_chk = data[:, i]
        chk_Sort = sort_U[:, i]
        l = r = 0
        rest = []
        for xj in chk_Sort:
            loaXj = cmk_chk[xj]
            while l < r and loaXj - cmk_chk[chk_Sort[l]] >= beta:
                l += 1
                rest.pop(0)
            while r < numSam and cmk_chk[chk_Sort[r]] - loaXj < beta:
                rest.append(chk_Sort[r])
                r += 1
            relation[i][xj][rest] = 1
        print("后", relation)


if __name__ == "__main__":
    datan = ["horse", "lymphography", "MADELON", "electrical", "MADELON",
             "letter"]
    with open(r"E:\123\噪声鲁棒及可分类邻域粗糙集 - 副本\结果\\" + "NSI.csv", "a", newline='', encoding="utf-8") as jg1:
        writ = csv.writer(jg1)
        writ.writerow(["Dataset", "NSI_before", "NSI_after"])
        for name in datan:
            df = pd.read_csv(r"E:\123\UIC\\" + name + ".csv", header=None)
            data = df.values
            s1 = time.process_time()
            relation_h(data, 1)  # the adjacency matrix of NSI before acceleration
            e1 = time.process_time()
            print(e1 - s1)
            s2 = time.process_time()
            sort_U = np.argsort(data[:, 0:-1], axis=0)  # Sort the dataset and store
            speedrelation_h(data, 1, sort_U)  # the adjacency matrix of NSI after acceleration
            e2 = time.process_time()
            print(e2 - s2)
            writ.writerow([name, e1 - s1, e2 - s2])
            print(name, e1 - s1, e2 - s2)
