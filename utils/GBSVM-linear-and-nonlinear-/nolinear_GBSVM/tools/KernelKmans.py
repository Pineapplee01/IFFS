from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_wine
import numpy as np
def eucliden_distance(one_sample,X):
    one_sample = one_sample.reshape(1,-1)
    distances = np.power(np.tile(one_sample,(X.shape[0],1))-X,2).sum(axis=1)
    return distances
#这个欧式距离没用了，留着作为比较吧
def HD_distance(one_sample,centroid,kernel):
    # print("jjjkjkj")
    # print(one_sample)
    # print(centroid)
    d1 = kernel(one_sample,one_sample)
    d2 = kernel(one_sample,centroid)
    d3 = kernel(centroid,centroid)
    return d1-2*d2+d3

class Kmeans():
    '''
    kernel K-means:
    k:int
    the number of kinds to be devided to
    max_iterations: int
    maximum of terms
    varepsilon: float
    Criteria for judging convergence,
    if every distance bentween the last and new center is less than varepsilon,we can say it is convergent
    kernel:str,name of the kernel
    '''
    def __init__(self, k=2, max_iterations=500, varepsilon=0.00001, kernel=None):
        self.k = k
        self.max_iterations = max_iterations
        self.varepsilon = varepsilon
        self.kernel = kernel
        np.random.seed(1)
    def init_random_centroids(self,X):
        n_samples, n_features = np.shape(X)
        centroids = np.zeros((self.k, n_features))
        for i in range(self.k):
            centroid = X[np.random.choice(range(n_samples))]
            centroids[i] = centroid
        return centroids
    def _closest_ventroid(self,sample,centroids):
        #distances = eucliden_distance(sample,centroids)
        distances = []
        for centroid in centroids:
            #在这里改成了对每一个中心点单独计算，distance函数只需要计算两个1*13的向量
            distance = HD_distance(sample,centroid,self.kernel)
            distances.append(distance)
        closest_i = distances.index(min(distances))
        return closest_i
    def create_clusters(self,centroids,X):
        clusters = [[]for _ in range (self.k)]
        for samples_i,sample in enumerate(X):
            #这里！是对X的每一条进行计算，传入函数的sample形状是（1，13）
            centroid_i = self._closest_ventroid(sample,centroids)
            clusters[centroid_i].append(samples_i)
        return clusters
    def update_centroids(self,clusters,X):
        n_features = np.shape(X)[1]
        centroids = np.zeros((self.k,n_features))
        for i, cluster in enumerate(clusters):
            centroid = np.mean(X[cluster], axis=0)
            centroids[i] = centroid
        return centroids

    def get_cluster_labels(self, clusters, X):
        y_pred = np.zeros(np.shape(X)[0])
        for cluster_i, cluster in enumerate(clusters):
            for sample_i in cluster:
                y_pred[sample_i] = cluster_i
        return y_pred
    def predict(self,X):
        centroids = self.init_random_centroids(X)
        for _ in range(self.max_iterations):
            clusters = self.create_clusters(centroids, X)
            former_centroids = centroids
            centroids = self.update_centroids(clusters, X)

            diff = centroids - former_centroids
            if diff.any() < self.varepsilon:
                break
        return self.get_cluster_labels(clusters, X)
        # return clusters

