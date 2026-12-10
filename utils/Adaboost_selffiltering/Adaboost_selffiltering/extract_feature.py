import numpy as np
import os
from keras.optimizers import SGD
from keras.preprocessing import image
from keras.applications.resnet50 import preprocess_input
import warnings
warnings.filterwarnings("ignore")
from IPython.display import Image

#模型2： vgg19
from keras.applications.vgg19 import VGG19
model = VGG19(weights=None)
model.load_weights(r'F:\迁移学习_openData\权重\vgg19_weights_tf_dim_ordering_tf_kernels.h5')
sgd = SGD(lr=0.0001, decay=1e-6, momentum=0.9, nesterov=True) #梯度下降
model.compile(optimizer=sgd, loss='categorical_crossentropy')

path_train = r'F:\self_filtering_othersData\path1\20%噪声\train'
path_test  = r'F:\self_filtering_othersData\path1\20%噪声\test'

from keras.models import Model
intermediate_layer_model = Model(input=model.input,output=model.get_layer('fc2').output)

def extrat_feature(path,intermediate_layer_model):
    feature = []  # 存储图像特征
    i=0
    for dirs in os.listdir(path):
        # print('类别：',int(dirs))
        # print(type(dirs))
        for filename in os.listdir(os.path.join(path, dirs)):
            img_path = os.path.join(os.path.join(path, dirs), filename)

            img = image.load_img(img_path,target_size=(224,224))
            Image(img)
            x = image.img_to_array(img)
            x = np.expand_dims(x,axis=0)
            x = preprocess_input(x)
            # 输出特征
            intermediate_output = intermediate_layer_model.predict(x)
            opo = [int(dirs)] + list(intermediate_output[0])
            feature.append(opo)
            i=i+1
            # print(intermediate_output.shape)
            # print(opo)
            print('picture: ',i)
    return feature

if __name__ == '__main__':
    print('提取特征中...')
    import time
    t1 = time.clock()
    feature_train = extrat_feature(path_train, intermediate_layer_model)
    feature_test  = extrat_feature(path_test , intermediate_layer_model)
    t2=time.clock()
    t = t2-t1

    print('提取特征时间:',t,' s')

    np.save(r'F:\adboost_noise\path1\train_feature_20%.npy',feature_train)
    np.save(r'F:\adboost_noise\path1\test_feature_20%.npy',feature_test)
    print('提取特征完成！')

