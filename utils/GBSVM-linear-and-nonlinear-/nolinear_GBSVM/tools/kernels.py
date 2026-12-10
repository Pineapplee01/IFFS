'''
created by Chenyufei on 2022/4/8
注意：包含的核函数，是对两个多维度向量进行计算，返回的内积是一个常数
input：sample， A ：两个1*n的向量
output：常数
'''

import numpy as np


# 线性核
def liner_kernel(sample, A, C=0):  # C为常数
    K = np.dot(sample.T, A) + C
    # print("KKK")
    # print(K)
    return K


# 高斯核
'''
theta:正态分布的theta
'''

def squared_exponential_kernel(sample, A, theta=1):
    delta = sample - A
    # print(delta)
    K = np.dot(delta.T, delta)
    K = np.exp(K / (-1 * theta ** 2))
    return K



# 多项式核函数
'''
alpha:slope
c:constant,c=0,同质多项核函数,c=1,不同质多项核函数
d:次数:多项式次数>=1
'''


def polynomial_kernel(sample, A, alpha=1, c=0, d=3):
    t = np.dot(sample.T, A)
    t = t * alpha + c
    K = t ** d
    return K


# 拉普拉斯核函数
def laplacian_kernel(sample, A, theta=1):
    delta = sample - A
    t = np.dot(delta.T, delta)
    t = pow(t, 0.5)
    K = np.exp(t / (-1 * theta))
    return K
