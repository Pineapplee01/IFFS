"""
    Author: Lasse Regin Nielsen
"""

from __future__ import division, print_function
import os
import numpy as np
import random as rnd
import math

from numpy import sqrt

filepath = os.path.dirname(os.path.abspath(__file__))


class SVM():
    """
        Simple implementation of a Support Vector Machine using the
        Sequential Minimal Optimization (SMO) algorithm for training.
    """

    def __init__(self, max_iter=3000, kernel_type='quadratic', C=1.0, epsilon=0.00001):
        self.kernels = {
            'linear': self.kernel_linear,
            'quadratic': self.kernel_quadratic,
            'gaussian': self.kernel_gaussian
        }
        self.max_iter = max_iter
        self.kernel_type = kernel_type
        self.C = C
        self.epsilon = epsilon


    def RR(self, i, j, x_i, x_j, granular_balls):
        kernel = self.kernels[self.kernel_type]
        R=0
        for ii in granular_balls[i]:
            for ij in granular_balls[j]:
                R += math.sqrt(kernel(np.array(ii[0:-2]), np.array(ii[0:-2])) - 2 * kernel(np.array(ii[0:-2]), np.array(x_i)) + kernel(np.array(x_i), np.array(x_i))) \
                     * math.sqrt(kernel(np.array(ij[0:-2]), np.array(ij[0:-2])) - 2 * kernel(np.array(ij[0:-2]), np.array(x_j)) + kernel(np.array(x_j), np.array(x_j)))
        return R/(len(granular_balls[i])*len(granular_balls[j]))



    def fit(self, X, R, y, granular_balls):
        # Initialization初始化
        n, d = X.shape[0], X.shape[1]
        alpha = np.zeros(n)
        kernel = self.kernels[self.kernel_type]
        count = 0
        while True:
            count += 1
            alpha_prev = np.copy(alpha)
            for j in range(0, n):
                i = self.get_rnd_int(0, n - 1, j)  # Get random int i~=j 获取随机
                x_i, x_j, y_i, y_j = X[i, :], X[j, :], y[i], y[j]
                k11 = kernel(x_i, x_i)
                k12 = kernel(x_i, x_j)
                k22 = kernel(x_j, x_j)
                k_ij = k11 + k22 - 2 * k12

                R_ii = self.RR(i, i, x_i, x_i, granular_balls)
                R_ij = self.RR(i, j, x_i, x_j, granular_balls)
                R_jj = self.RR(j, j, x_j, x_j, granular_balls)
                sum_R1 = 0  # sum R1i
                sum_R2 = 0  # sum R2i
                s = y_i * y_j
                for ii in range(len(R)):
                    if (ii != i) & (ii != j):
                        sum_R1 = sum_R1 + self.RR(i, ii, x_i, X[ii, :], granular_balls)
                        sum_R2 = sum_R2 + self.RR(j, ii, x_j, X[ii, :], granular_balls)
                        # print( "R[i]", R[i],"R[ii]", R[ii])
                A = np.zeros(len(X[0]))
                B = 0
                for k in range(len(alpha)):
                    A = A + alpha[k] * y[k] * X[k]
                    B = B + alpha[k] * R[k]
                A = np.sqrt(np.sum([i * i for i in A]))
                lambda1 = (2 * A - B) / (B + 0.001)
                # print("lambda1", lambda1, "B",B)
                if k_ij == 0:
                    continue
                alpha_prime_j, alpha_prime_i = alpha[j], alpha[i]

                (L, H) = self.compute_L_H(self.C, alpha_prime_j, alpha_prime_i, y_j, y_i)

                # Compute model parameters计算模型参数
                self.w = self.calc_w(alpha, y, X,R)
                self.b = self.calc_b(X, y, self.w)##

                # Compute E_i, E_j
                E_i = self.E(x_i, y_i, self.w, self.b)
                E_j = self.E(x_j, y_j, self.w, self.b)

                # Set new alpha values设置新的alpha值

                eta = k11 + k22 - 2 * k12 - lambda1 * R_ii - lambda1 * R_jj + 2 * y_i * y_j * R_ij
                a2_1 = alpha_prime_j * (k11 - 2 * k12 + k22 - lambda1 * R_ii - s * R_ij) + y_j * (E_i - E_j) - lambda1 * (
                            alpha_prime_i * s * R_ii + s * sum_R1 - sum_R2)
                # print("alpha_prime_j ",alpha_prime_j ,"sum_R1",sum_R1,"sum_R2",sum_R1, "eta", eta)
                alpha[j] = a2_1 / eta

                alpha[j] = max(alpha[j], L)
                alpha[j] = min(alpha[j], H)

                alpha[i] = alpha_prime_i + y_i * y_j * (alpha_prime_j - alpha[j])
                #    alpha[j] = alpha_prime_j + float(y_j * (E_i - E_j))/k_ij
                # # 近似函数的差值变化
                # A_1 = np.zeros(len(X[0]))
                # B_1 = 0
                # t_x = 0
                # for k in range(len(alpha)):
                #     A_1 = A_1 + alpha[k] * y[k] * X[k]
                #     B_1 = B_1 + alpha[k] * R[k]
                #     t_x += alpha[k]
                # # A_1 = np.sqrt(np.sum([i * i for i in A]))
                # A_1 = np.sqrt(np.sum(A_1 ** 2))
                # wl = A_1 - B_1
                # L_1 = (np.square(wl) / 2) - t_x  # 目标函数原始的
                # L_2 = (np.square(A_1) - lambda1 * np.square(B_1)) / 2 - t_x  # 近似函数
                # print("lambda1", lambda1)
                # print("近似目标函数值：",L_2)
                # print("原始目标函数值：", L_1)
                # print("最小值的误差：", L_1 - L_2)
            # # 验证;
            # A_2 = np.zeros(len(X[0]))
            # B_2 = 0
            # t_x1 = 0
            # alpha1 = alpha + np.ones(len(alpha)) * 0.1
            # for k in range(len(alpha1)):
            #     A_2 = A_2 + alpha1[k] * y[k] * X[k]
            #     B_2 = B_2 + alpha1[k] * R[k]
            #     t_x1 += alpha1[k]
            # # A_1 = np.sqrt(np.sum([i * i for i in A]))
            # A_2 = np.sqrt(np.sum(A_2 ** 2))
            # wl2 = A_2 - B_2
            # L_11 = (np.square(wl2) / 2) - t_x  # 目标函数原始的
            # print("原始目标函数附近值：", L_11)
                # print("附近误差：", L_11 - L_2)
            # Check convergence检查收敛性
            diff = np.linalg.norm(alpha - alpha_prev)
            if diff < self.epsilon:
                break

            if count >= self.max_iter:
                print("Iteration number exceeded the max of %d iterations" % (self.max_iter))
                break

        # Compute final model parameters linear
        self.b = self.calc_b(X, y, self.w)
        # if self.kernel_type == 'quadratic' or 'gaussian':
        #     self.w = self.calc_w(alpha, y, X, R)

        # if self.kernel_type == 'gaussian':
        #     self.w = self.gaussian_kernel(x, y, 1.0)

        # Get support vectors
        alpha_idx = np.where(alpha > 0)[0]
        support_vectors = X[alpha_idx, :]
        # print('support_vectors***',support_vectors)
        # print('count***', count)
        return support_vectors, count

    def predict(self, X):
        return self.h(X, self.w, self.b)

    def calc_b(self, X, y, w, torch=None):
        b_tmp = y - np.dot(w.T, X.T)
        return np.mean(b_tmp)


    def calc_w(self, alpha, y, X, R):
        # print('alpha***********',alpha)
        A_2 = np.zeros(len(X[0]))
        B_2 = 0
        t_x2 = 0
        for k in range(len(alpha)):
            A_2 = A_2 + alpha[k] * y[k] * X[k]
            B_2 = B_2 + alpha[k] * R[k]
            t_x2 += alpha[k]
        # A_1 = np.sqrt(np.sum([i * i for i in A]))
        A_22 = np.sqrt(np.sum(A_2 ** 2))
        w = ((A_22 - B_2) * A_2) / A_22
        return w

    # Prediction
    def h(self, X, w, b):
        return np.sign(np.dot(w.T, X.T) + b).astype(int)

    # Prediction error
    def E(self, x_k, y_k, w, b):
        return self.h(x_k, w, b) - y_k

    def compute_L_H(self, C, alpha_prime_j, alpha_prime_i, y_j, y_i):
        if (y_i != y_j):
            return (max(0, alpha_prime_j - alpha_prime_i), min(C, C - alpha_prime_i + alpha_prime_j))
        else:
            return (max(0, alpha_prime_i + alpha_prime_j - C), min(C, alpha_prime_i + alpha_prime_j))

    def get_rnd_int(self, a, b, z):
        i = z
        cnt = 0
        while i == z and cnt < 1000:
            i = rnd.randint(a, b)
            cnt = cnt + 1
        return i

    # Define kernels定义核函数
    def kernel_linear(self, x1, x2):
        return np.dot(x1, x2.T)

    def kernel_quadratic(self, x1, x2):
        return (np.dot(x1, x2.T) ** 2)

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
