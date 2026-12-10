from NSF.noise_self_filtering import noise_self_filtering
from NSF.tools import load_data, cal_sample_weight
from NSF.relative_density import relative_density
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
import pandas as pd
import numpy as np



def grid_search_cv(train, kernel):
    """交叉验证寻找最优的C以及gamma"""
    C = np.logspace(-8, 8, 17, base=2)
    model = SVC(kernel=kernel)
    param_grid = {"C": C}

    clf = GridSearchCV(estimator=model, param_grid=param_grid)
    clf.fit(train[:, 1:], train[:, 0])
    bestC = clf.best_params_["C"]

    return bestC



def linear_svm(train, test, sample_weight=None, C=1.0):
    """linear-hinge accuracy"""
    kernel = "linear"
    # C = grid_search_cv(train, kernel) # grid_search
    model = SVC(kernel=kernel, C=C)

    if sample_weight is None:
        model.fit(train[:, 1:], train[:, 0])
    else:
        model.fit(train[:, 1:], train[:, 0], sample_weight=sample_weight)
    acc = model.score(test[:, 1:], test[:, 0])
    acc = acc * 100
    return acc




def main_train(key, noise, sigma_chosen=1, divide_num=10):
    temp_acc = []
    print(key, "数据集 ", "噪声率为：", noise, sep="")

    # for i in range(divide_num):
    i = 0
    while True:
        if i >= 10:
            break
        train, test = load_data(key, 0.25, noise)
        sample_weight = cal_sample_weight(train, noise, sigma_chosen=sigma_chosen)
        # C = grid_search_cv(train, "linear")
        C = 1.0

        acc0 = linear_svm(train, test, C=C)                              # linear-hinge_loss
        acc1 = linear_svm(train, test, C=C, sample_weight=sample_weight) # IW
        # if acc0 - acc1 >= 2:
        #     continue
        i += 1
        clean_train = relative_density(train)                            # RD
        acc2 = linear_svm(clean_train, test, C=C)

        # acc3 = relative_proba_density(train, test, C=C, method="linear_SVM", rpd_method="KLIEP",
        #                               sigma_chosen=sigma_chosen)         # kRPD
        # acc4 = relative_proba_density(train, test, C=C, method="linear_SVM",
        #                               rpd_method="classifier")           # cRPD


        acc3 = noise_self_filtering(train, test, method="linear_SVM")
        acc4 = noise_self_filtering(train, test, method="linear_SVM")


        temp_acc.append([acc0, acc1, acc2, acc3, acc4])
        print("svm:", acc0, "iw:", acc1, "rd:", acc2, "nsf:", acc3, "nsf_1:", acc4)

    mean_acc = np.mean(temp_acc, axis=0)
    std_acc = np.round(np.std(temp_acc, axis=0), 2)
    round_acc = np.round(mean_acc, 2)

    print("SVM:%.2lf±%.2lf" % (round_acc[0], std_acc[0]), "IW:%.2lf±%.2lf" % (round_acc[1], std_acc[1]),
          "RD:%.2lf±%.2lf" % (round_acc[2], std_acc[2]), "NSF:%.2lf±%.2lf" % (round_acc[3], std_acc[3]),
          "NSF_1:%.2lf±%.2lf" % (round_acc[4], std_acc[4]))
    print()

    return mean_acc, std_acc




def main(sigma_chosen=1):
    import warnings
    warnings.filterwarnings("ignore")

    keys = ["breastcancer", "diabetes", "german", "heart", "image", "thyroid"]
    noises = [(0.2, 0.2), (0.3, 0.1), (0.4, 0.4)]

    acc_all = []
    std_all = []
    for key in keys:
        for noise in noises:
            mean_acc, std_acc = main_train(key, noise, sigma_chosen=sigma_chosen)
            acc_all.append(mean_acc)
            std_all.append(std_acc)
    mean = np.round(np.mean(acc_all, axis=0), 2)
    mean_all = np.round(acc_all, 2)

    temp_all = []
    for i, j in zip(mean_all, std_all):
        result0 = "%.2lf ± %.2lf" % (i[0], j[0])
        result1 = "%.2lf ± %.2lf" % (i[1], j[1])
        result2 = "%.2lf ± %.2lf" % (i[2], j[2])
        result3 = "%.2lf ± %.2lf" % (i[3], j[3])
        result4 = "%.2lf ± %.2lf" % (i[4], j[4])
        result = [result0, result1, result2, result3, result4]
        temp_all.append(result)

    temp_all.append(list(mean))
    temp_all = pd.DataFrame(temp_all, columns=["SVM", "IW", "RD", "NSF", "NSF_1"])
    temp_all.to_csv(r"../record_data//%d_linear_SVM.csv" % (sigma_chosen), index=False)

    print("SVM_mean:", mean[0], "IW_mean:", mean[1], "RD_mean:", mean[2], "NSF_mean:", mean[3], "NSF_1_mean:", mean[4])
    print()




if __name__=="__main__":
    sigma_chosens = np.logspace(0, 8, 9, base=2)
    sigma_chosens = [16]
    for sigma_chosen in sigma_chosens:
        print("当前核宽度为：", sigma_chosen)
        main(sigma_chosen=sigma_chosen)
        print()
        print()
