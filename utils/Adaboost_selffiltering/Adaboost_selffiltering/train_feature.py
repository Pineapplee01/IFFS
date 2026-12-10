import numpy as np
import random
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import AdaBoostClassifier

def shuffle_array(x):
    m = len(x)
    index = [i for i in range(m)]
    random.shuffle(index)
    x_mat = []
    for id in index:
        x_mat.append(x[id])
    return np.asarray(x_mat)

def compute_accuracy(real,predict):
    m = len(real)
    # print(real)
    # print(predict)
    preaggError = np.multiply(np.mat(real).T != np.mat(predict).T, np.ones((m, 1)))  # 计算错误分类数目
    preerrorRate = preaggError.sum() / m  # test预测分类错误率
    accuracy = 1 - preerrorRate
    return accuracy

def getLoss(score,label):
    m = len(label)
    loss=[]
    for i in range(m):
        if label[i]==0:
            loss.append(score[i][1])
        else:
            loss.append(score[i][0])
    return loss

def getData(data1,data2,EE,loss):
    k=len(EE)
    print('len(EE):',len(EE))
    print('len(loss):', len(loss))
    new_EEdata1 = []
    new_EEdata2 = []
    ErrorLoss   = []
    new_RRdata1 = []
    new_RRdata2 = []
    for i in range(k):
        if EE[i][0]!=0:
            new_EEdata1.append(data1[i])
            new_EEdata2.append(data2[i])
            ErrorLoss.append(loss[i])
        else:
            new_RRdata1.append(data1[i])
            new_RRdata2.append(data2[i])

    return np.asarray(new_EEdata1),np.asarray(new_EEdata2),ErrorLoss,\
            np.asarray(new_RRdata1),np.asarray(new_RRdata2)


def selfFilterTraining(k):

    #预测训练集类别标签
    predict=model2.predict(train_x)
    Errors = np.multiply(np.mat(train_y).T != np.mat(predict).T, np.ones((m, 1)))  # 计算错误分类数目
    # Rights = np.multiply(np.mat(label).T == np.mat(predict).T, np.ones((m, 1)))  # 计算正确分类数目

    # Errors_loss_once = np.multiply(np.mat(loss).T, Errors)
    Errors_train_x,Errors_train_y,Errors_loss,Rights_train_x, Rights_train_y = getData(train_x,train_y,Errors,loss)


    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=2, n_jobs=4)
    kmeans = kmeans.fit(np.mat(Errors_loss).T)
    klabel = kmeans.labels_
    k_len = len(set(klabel))
    print('k_len:',k_len)

    if k_len==1:
        train_new_x = Rights_train_x
        train_new_y = Rights_train_y

    else:
        new_train1_x = []
        new_train1_y = []
        Errors_loss_1 = []
        new_train2_x = []
        new_train2_y = []
        Errors_loss_2 = []
        for i in range(len(Errors_train_x)):
            if klabel[i]==0:
                Errors_loss_1.append(Errors_loss[i])
                new_train1_x.append(Errors_train_x[i])
                new_train1_y.append(Errors_train_y[i])
            else:
                Errors_loss_2.append(Errors_loss[i])
                new_train2_x.append(Errors_train_x[i])
                new_train2_y.append(Errors_train_y[i])
        new_train1_x = np.asarray(new_train1_x)
        new_train1_y = np.asarray(new_train1_y)
        new_train2_x = np.asarray(new_train2_x)
        new_train2_y = np.asarray(new_train2_y)

        if np.min(Errors_loss_1) < np.min(Errors_loss_2):
            train_error_x = new_train1_x
            train_error_y = new_train1_y
        else:
            train_error_x = new_train2_x
            train_error_y = new_train2_y

        train_right_x = Rights_train_x
        train_right_y = Rights_train_y

        train_new_x = np.concatenate((train_error_x,train_right_x))
        train_new_y = np.concatenate((train_error_y,train_right_y))

    return train_new_x,train_new_y


if __name__ == '__main__':
    #载入数据
    train = np.load(r'F:\adboost_noise\train_feature_20%.npy')
    test  = np.load(r'F:\adboost_noise\test_feature_20%.npy')
    train_x = train[:,1:]
    train_y = train[:,0]
    test_x  = test[:,1:]
    test_y  = test[:,0]
    m = len(train_y)

    val_accuarcy1 = []
    val_accuarcy2 = []
    tra_accuarcy1 = []
    tra_accuarcy2 = []

    clf = AdaBoostClassifier(n_estimators=50)
    model = clf.fit(train_x, train_y)

    pre = model.predict(test_x)
    acc = compute_accuracy(test_y, pre)
    tra = model.predict(train_x)
    tacc = compute_accuracy(train_y, tra)
    val_accuarcy1.append(acc)
    tra_accuarcy1.append(tacc)
    print('原预测精度：', acc)
    val_accuarcy2.append(acc)
    tra_accuarcy2.append(tacc)
    print('现预测精度：', acc)

    print('val_accuarcy1:', val_accuarcy1)
    print('val_accuarcy2:', val_accuarcy2)
    np.save('val_accuarcy1.npy', val_accuarcy1)
    np.save('val_accuarcy2.npy', val_accuarcy2)

    from sklearn.externals import joblib
    joblib.dump(model, 'model.m')

    for i in range(100):

        from sklearn.externals import joblib
        model2 = joblib.load('model.m')
        train_pro = model2.predict_proba(train_x)
        loss = getLoss(train_pro, train_y)
        t_ou_x, t_ou_y = selfFilterTraining(i)
        print('len(t_ou_y):',len(t_ou_y))
        print('*************************第%d次训练*************************' % (i+1))
        clf = AdaBoostClassifier(n_estimators=50)
        model1 = clf.fit(train_x,train_y)

        clf = AdaBoostClassifier(n_estimators=50)
        model2 = clf.fit(t_ou_x, t_ou_y)
        from sklearn.externals import joblib
        joblib.dump(model2, 'model.m')

        pre1 = model1.predict(test_x)
        acc1 = compute_accuracy(test_y,pre1)
        tra1 = model.predict(train_x)
        tacc1 = compute_accuracy(train_y, tra1)
        val_accuarcy1.append(acc1)
        tra_accuarcy1.append(tacc1)
        print('原预测精度：',acc1)

        pre2 = model2.predict(test_x)
        acc2 = compute_accuracy(test_y, pre2)
        tra2 = model.predict(t_ou_x)
        tacc2 = compute_accuracy(t_ou_y, tra2)
        val_accuarcy2.append(acc2)
        tra_accuarcy2.append(tacc2)
        print('现预测精度：', acc2)

        print('val_accuarcy1:', val_accuarcy1)
        print('val_accuarcy2:', val_accuarcy2)
        print('tra_accuarcy1:', tra_accuarcy1)
        print('tra_accuarcy2:', tra_accuarcy2)
        np.save('val_accuarcy1.npy', val_accuarcy1)
        np.save('val_accuarcy2.npy', val_accuarcy2)
        np.save('tra_accuarcy1.npy', tra_accuarcy1)
        np.save('tra_accuarcy2.npy', tra_accuarcy2)

    import pandas as pd
    data = pd.DataFrame()
    data['The original algorithm'] = np.mat(val_accuarcy1).flatten().tolist()[0]
    data['Our algorithm'] = np.mat(val_accuarcy2).flatten().tolist()[0]
    import matplotlib.pyplot as plt

    data.plot()
    plt.show()