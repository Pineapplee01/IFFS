# -*- coding: utf-8 -*-
# @Time    : 2018/5/19 14:16
# @Author  : Kange Liu
# @Email   : kang_liu2@163.com
# @File    : Analysis_data.py
# @Software: Pycharm Community Edition

import pandas as pd
import numpy as np
import os

def load_data(key, line):
    path = r"../record_data/"
    sigma_chosens = np.logspace(0, 8, 9, base=2)
    data = pd.DataFrame(columns=["LR","IW","RD","NFS","NFS_1","sigma_chosen"])

    for i in sigma_chosens:
        temp_data = pd.read_csv(path+"%d_%s.csv" % (i, key))
        if key != "linear_LR":
            temp_data.columns = ["LR","IW","RD","NFS","NFS_1"]
        temp_data["sigma_chosen"] = [i] * len(temp_data)
        temp_data = temp_data.loc[line, :]
        data = data.append(temp_data)

    return data

def analy(data, sta_data, line, key):
    path = r"D:\analysis/"
    data["new_LR"] = data["LR"].apply(lambda x: x.strip().split("±")[0].strip())
    data["new_IW"] = data["IW"].apply(lambda x: x.strip().split("±")[0].strip())
    data["new_RD"] = data["RD"].apply(lambda x: x.strip().split("±")[0].strip())
    data["new_NFS"] = data["NFS"].apply(lambda x: x.strip().split("±")[0].strip())
    data["new_NFS_1"] = data["NFS_1"].apply(lambda x: x.strip().split("±")[0].strip())

    new_path = path+ "%d_%s.csv" % (line+1, key)
    data.to_csv(new_path,index=False)
    data = pd.read_csv(new_path)

    LR = list(data.loc[np.argmax(data["new_LR"]), ["new_LR", "sigma_chosen"]])
    IW = list(data.loc[np.argmax(data["new_IW"]), ["new_IW", "sigma_chosen"]])
    RD = list(data.loc[np.argmax(data["new_RD"]), ["new_RD", "sigma_chosen"]])
    NFS = list(data.loc[np.argmax(data["new_NFS"]), ["new_NFS", "sigma_chosen"]])
    NFS_1 = list(data.loc[np.argmax(data["new_NFS_1"]), ["new_NFS_1", "sigma_chosen"]])

    LR = "%.2f%%(%d)"%(LR[0], LR[1])
    IW = "%.2f%%(%d)"%(IW[0], IW[1])
    RD = "%.2f%%(%d)"%(RD[0], RD[1])
    NFS = "%.2f%%(%d)"%(NFS[0], NFS[1])
    NFS_1 = "%.2f%%(%d)"%(NFS_1[0], NFS_1[1])


    sta_data.loc[line, :] = [LR, IW, RD, NFS, NFS_1]

    return sta_data




def main():
    path_temp = r"D://analysis/temp/"
    keys = ["linear_LR_","linear_SVM","kernel_LR","kernel_SVM"]
    for key in keys:
        print("当前方法为：",key)
        # sta_data = pd.DataFrame(columns=["LR","LR_sigma","IW","IW_sigma","RD","RD_sigma","kRPD","kRPD_sigma","cRPD","cRPD_sigma"])
        sta_data = pd.DataFrame(columns=["LR","IW","RD","NFS","NFS_1"])
        for i in range(19):
            data = load_data(key, i)
            sta_data = analy(data, sta_data, i, key)
            if i == 18:
                # sta_data["LR"] = sta_data[["LR","LR_sigma"]].apply(lambda x: str("%s%(%s)"%(x["LR"], x["LR_sigma"])))
                sta_data.to_csv(path_temp + "%s.csv" % (key), index=False)

if __name__ == '__main__':
    main()





