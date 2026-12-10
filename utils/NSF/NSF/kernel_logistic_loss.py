from NSF.noise_self_filtering import noise_self_filtering
from NSF.tools import load_data, cal_sample_weight
from NSF.relative_density import relative_density
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
import pandas as pd
import numpy as np



def kernel_LR(train, test, sample_weight=None):
    """kernel-logistic accuracy"""

    model = LogisticRegression()
    kernel_train = rbf_kernel(train[:, 1:], train[:, 1:])
    kernel_test = rbf_kernel(test[:, 1:], train[:, 1:])

    if sample_weight is None:
        model.fit(kernel_train, train[:, 0])
    else:
        model.fit(kernel_train, train[:, 0], sample_weight=sample_weight)

    accuracy = model.score(kernel_test, test[:, 0])
    accuracy *= 100
    return accuracy


def main_train(key, noise, sigma_chosen=1, divide_num=10):
    print(key, "数据集 ", "噪声率为：", noise, sep="")
    temp_acc = []
    for i in range(divide_num):

        train, test = load_data(key, 0.25, noise)
        sample_weight = cal_sample_weight(train, noise, sigma_chosen=sigma_chosen)

        acc0 = kernel_LR(train, test)                              # kernel_logistic_loss
        acc1 = kernel_LR(train, test, sample_weight=sample_weight) # IW

        clean_train = relative_density(train)                      # RD
        acc2 = kernel_LR(clean_train, test)

        # acc3 = relative_proba_density(train, test, method="kernel_LR", rpd_method="KLIEP",
        #                               sigma_chosen=sigma_chosen)   # kRPD
        # acc4 = relative_proba_density(train, test, method="kernel_LR",
        #                               rpd_method="classifier")     # cRPD

        acc3 = noise_self_filtering(train, test, method="kernel_LR")
        acc4 = noise_self_filtering(train, test, method="kernel_LR")

        temp_acc.append([acc0, acc1, acc2, acc3, acc4])

        print("klr:", acc0, "iw:", acc1, "rd:", acc2, "NSF:", acc3, "NSF_1:", acc4)
    mean_acc = np.mean(temp_acc, axis=0)
    std_acc = np.round(np.std(temp_acc, axis=0), 2)
    round_acc = np.round(mean_acc, 2)

    print("KLR:%.2lf±%.2lf" % (round_acc[0], std_acc[0]), "IW:%.2lf±%.2lf" % (round_acc[1], std_acc[1]),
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
    temp_all = pd.DataFrame(temp_all, columns=["KLR", "IW", "RD", "NSF", "NSF_1"])
    temp_all.to_csv(r"../record_data//%d_kernel_LR.csv" % (sigma_chosen), index=False)

    print("KLR_mean:", mean[0], "IW_mean:", mean[1], "RD_mean:", mean[2], "NSF_mean:", mean[3], "NSF_1_mean:", mean[4])
    print()


if __name__=="__main__":

    sigma_chosens = np.logspace(0, 8, 9, base=2)
    for sigma_chosen in sigma_chosens:
        print("当前核宽度为：", sigma_chosen)
        main(sigma_chosen=sigma_chosen)
        print()
        print()
