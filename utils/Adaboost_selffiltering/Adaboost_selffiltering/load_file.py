import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

index=['VGG16', 'VGG19', 'ResNet50', 'InceptionV3', 'Xception','Vote','PickOver','Probability']
columns = ['Data%d' % i for i in range(1,13)]
data = pd.DataFrame(index=index,columns=columns)
data_train_acc= pd.DataFrame(index=index[:5],columns=columns)
data_train_time= pd.DataFrame(index=index[:5],columns=columns)

#path1
data1_train_acc=[]
data1_train_time=[]
data1=[]
data1_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\VGG16_Data.npy')
data1_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\VGG19_Data.npy')
data1_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\ResNet50_Data.npy')
data1_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\InceptionV3_Data.npy')
data1_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\Xception_Data.npy')
data1_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\Vote_Data.npy')
data1_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\PickOver_Data.npy')
data1_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path1\Score_Data.npy')
data1.append(data1_VGG16[0][0])
data1.append(data1_VGG19[0][0])
data1.append(data1_ResNet50[0][0])
data1.append(data1_InceptionV3[0][0])
data1.append(data1_Xception[0][0])
data1.append(data1_Vote[0])
data1.append(float(data1_PickOver[0]))
data1.append(data1_Probability[0])
data['Data1']=data1
print('data1_pickover:',data1_PickOver[1:])

data1_train_acc.append(data1_VGG16[0][-1])
data1_train_acc.append(data1_VGG19[0][-1])
data1_train_acc.append(data1_ResNet50[0][-1])
data1_train_acc.append(data1_InceptionV3[0][-1])
data1_train_acc.append(data1_Xception[0][-1])
data_train_acc['Data1']= data1_train_acc

data1_train_time.append(data1_VGG16[0][-2])
data1_train_time.append(data1_VGG19[0][-2])
data1_train_time.append(data1_ResNet50[0][-2])
data1_train_time.append(data1_InceptionV3[0][-2])
data1_train_time.append(data1_Xception[0][-2])
data_train_time['Data1'] = data1_train_time

#path2
data2_train_acc=[]
data2_train_time=[]
data2=[]
data2_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\VGG16_Data.npy')
data2_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\VGG19_Data.npy')
data2_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\ResNet50_Data.npy')
data2_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\InceptionV3_Data.npy')
data2_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\Xception_Data.npy')
data2_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\Vote_Data.npy')
data2_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\PickOver_Data.npy')
data2_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path2\Score_Data.npy')
data2.append(data2_VGG16[0][0])
data2.append(data2_VGG19[0][0])
data2.append(data2_ResNet50[0][0])
data2.append(data2_InceptionV3[0][0])
data2.append(data2_Xception[0][0])
data2.append(data2_Vote[0])
data2.append(float(data2_PickOver[0]))
data2.append(data2_Probability[0])
data['Data2']=data2
print('data2_pickover:',data2_PickOver[1:])

data2_train_acc.append(data2_VGG16[0][-1])
data2_train_acc.append(data2_VGG19[0][-1])
data2_train_acc.append(data2_ResNet50[0][-1])
data2_train_acc.append(data2_InceptionV3[0][-1])
data2_train_acc.append(data2_Xception[0][-1])
data_train_acc['Data2']= data2_train_acc

data2_train_time.append(data2_VGG16[0][-2])
data2_train_time.append(data2_VGG19[0][-2])
data2_train_time.append(data2_ResNet50[0][-2])
data2_train_time.append(data2_InceptionV3[0][-2])
data2_train_time.append(data2_Xception[0][-2])
data_train_time['Data2'] = data2_train_time

#path3
data3_train_acc = []
data3_train_time=[]
data3=[]
data3_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\VGG16_Data.npy')
data3_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\VGG19_Data.npy')
data3_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\ResNet50_Data.npy')
data3_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\InceptionV3_Data.npy')
data3_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\Xception_Data.npy')
data3_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\Vote_Data.npy')
data3_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\PickOver_Data.npy')
data3_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path3\Score_Data.npy')
data3.append(data3_VGG16[0][0])
data3.append(data3_VGG19[0][0])
data3.append(data3_ResNet50[0][0])
data3.append(data3_InceptionV3[0][0])
data3.append(data3_Xception[0][0])
data3.append(data3_Vote[0])
data3.append(float(data3_PickOver[0]))
data3.append(data3_Probability[0])
data['Data3']=data3
print('data3_pickover:',data3_PickOver[1:])

data3_train_acc.append(data3_VGG16[0][-1])
data3_train_acc.append(data3_VGG19[0][-1])
data3_train_acc.append(data3_ResNet50[0][-1])
data3_train_acc.append(data3_InceptionV3[0][-1])
data3_train_acc.append(data3_Xception[0][-1])
data_train_acc['Data3']= data3_train_acc

data3_train_time.append(data3_VGG16[0][-2])
data3_train_time.append(data3_VGG19[0][-2])
data3_train_time.append(data3_ResNet50[0][-2])
data3_train_time.append(data3_InceptionV3[0][-2])
data3_train_time.append(data3_Xception[0][-2])
data_train_time['Data3'] = data3_train_time

#path4
data4_train_acc=[]
data4_train_time=[]
data4=[]
data4_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\VGG16_Data.npy')
data4_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\VGG19_Data.npy')
data4_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\ResNet50_Data.npy')
data4_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\InceptionV3_Data.npy')
data4_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\Xception_Data.npy')
data4_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\Vote_Data.npy')
data4_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\PickOver_Data.npy')
data4_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path4\Score_Data.npy')
data4.append(data4_VGG16[0][0])
data4.append(data4_VGG19[0][0])
data4.append(data4_ResNet50[0][0])
data4.append(data4_InceptionV3[0][0])
data4.append(data4_Xception[0][0])
data4.append(data4_Vote[0])
data4.append(float(data4_PickOver[0]))
data4.append(data4_Probability[0])
data['Data4']=data4
print('data4_pickover:',data4_PickOver[1:])

data4_train_acc.append(data4_VGG16[0][-1])
data4_train_acc.append(data4_VGG19[0][-1])
data4_train_acc.append(data4_ResNet50[0][-1])
data4_train_acc.append(data4_InceptionV3[0][-1])
data4_train_acc.append(data4_Xception[0][-1])
data_train_acc['Data4']= data4_train_acc

data4_train_time.append(data4_VGG16[0][-2])
data4_train_time.append(data4_VGG19[0][-2])
data4_train_time.append(data4_ResNet50[0][-2])
data4_train_time.append(data4_InceptionV3[0][-2])
data4_train_time.append(data4_Xception[0][-2])
data_train_time['Data4'] = data4_train_time


#path5
data5_train_acc=[]
data5_train_time=[]
data5=[]
data5_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\VGG16_Data.npy')
data5_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\VGG19_Data.npy')
data5_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\ResNet50_Data.npy')
data5_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\InceptionV3_Data.npy')
data5_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\Xception_Data.npy')
data5_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\Vote_Data.npy')
data5_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\PickOver_Data.npy')
data5_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path5\Score_Data.npy')
data5.append(data5_VGG16[0][0])
data5.append(data5_VGG19[0][0])
data5.append(data5_ResNet50[0][0])
data5.append(data5_InceptionV3[0][0])
data5.append(data5_Xception[0][0])
data5.append(data5_Vote[0])
data5.append(float(data5_PickOver[0]))
data5.append(data5_Probability[0])
data['Data5']=data5
print('data5_pickover:',data5_PickOver[1:])

data5_train_acc.append(data5_VGG16[0][-1])
data5_train_acc.append(data5_VGG19[0][-1])
data5_train_acc.append(data5_ResNet50[0][-1])
data5_train_acc.append(data5_InceptionV3[0][-1])
data5_train_acc.append(data5_Xception[0][-1])
data_train_acc['Data5']= data5_train_acc

data5_train_time.append(data5_VGG16[0][-2])
data5_train_time.append(data5_VGG19[0][-2])
data5_train_time.append(data5_ResNet50[0][-2])
data5_train_time.append(data5_InceptionV3[0][-2])
data5_train_time.append(data5_Xception[0][-2])
data_train_time['Data5'] = data5_train_time

#path6
data6_train_acc=[]
data6_train_time=[]
data6=[]
data6_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\VGG16_Data.npy')
data6_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\VGG19_Data.npy')
data6_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\ResNet50_Data.npy')
data6_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\InceptionV3_Data.npy')
data6_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\Xception_Data.npy')
data6_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\Vote_Data.npy')
data6_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\PickOver_Data.npy')
data6_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path6\Score_Data.npy')
data6.append(data6_VGG16[0][0])
data6.append(data6_VGG19[0][0])
data6.append(data6_ResNet50[0][0])
data6.append(data6_InceptionV3[0][0])
data6.append(data6_Xception[0][0])
data6.append(data6_Vote[0])
data6.append(float(data6_PickOver[0]))
data6.append(data6_Probability[0])
data['Data6']=data6
print('data6_pickover:',data6_PickOver[1:])

data6_train_acc.append(data6_VGG16[0][-1])
data6_train_acc.append(data6_VGG19[0][-1])
data6_train_acc.append(data6_ResNet50[0][-1])
data6_train_acc.append(data6_InceptionV3[0][-1])
data6_train_acc.append(data6_Xception[0][-1])
data_train_acc['Data6']= data6_train_acc

data6_train_time.append(data6_VGG16[0][-2])
data6_train_time.append(data6_VGG19[0][-2])
data6_train_time.append(data6_ResNet50[0][-2])
data6_train_time.append(data6_InceptionV3[0][-2])
data6_train_time.append(data6_Xception[0][-2])
data_train_time['Data6'] = data6_train_time

#path7
data7_train_acc=[]
data7_train_time=[]
data7=[]
data7_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\VGG16_Data.npy')
data7_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\VGG19_Data.npy')
data7_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\ResNet50_Data.npy')
data7_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\InceptionV3_Data.npy')
data7_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\Xception_Data.npy')
data7_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\Vote_Data.npy')
data7_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\PickOver_Data.npy')
data7_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path7\Score_Data.npy')
data7.append(data7_VGG16[0][0])
data7.append(data7_VGG19[0][0])
data7.append(data7_ResNet50[0][0])
data7.append(data7_InceptionV3[0][0])
data7.append(data7_Xception[0][0])
data7.append(data7_Vote[0])
data7.append(float(data7_PickOver[0]))
data7.append(data7_Probability[0])
data['Data7']=data7
print('data7_pickover:',data7_PickOver[1:])

data7_train_acc.append(data7_VGG16[0][-1])
data7_train_acc.append(data7_VGG19[0][-1])
data7_train_acc.append(data7_ResNet50[0][-1])
data7_train_acc.append(data7_InceptionV3[0][-1])
data7_train_acc.append(data7_Xception[0][-1])
data_train_acc['Data7']= data7_train_acc

data7_train_time.append(data7_VGG16[0][-2])
data7_train_time.append(data7_VGG19[0][-2])
data7_train_time.append(data7_ResNet50[0][-2])
data7_train_time.append(data7_InceptionV3[0][-2])
data7_train_time.append(data7_Xception[0][-2])
data_train_time['Data7'] = data7_train_time

#path8
data8_train_acc=[]
data8_train_time=[]
data8=[]
data8_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\VGG16_Data.npy')
data8_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\VGG19_Data.npy')
data8_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\ResNet50_Data.npy')
data8_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\InceptionV3_Data.npy')
data8_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\Xception_Data.npy')
data8_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\Vote_Data.npy')
data8_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\PickOver_Data.npy')
data8_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path8\Score_Data.npy')
data8.append(data8_VGG16[0][0])
data8.append(data8_VGG19[0][0])
data8.append(data8_ResNet50[0][0])
data8.append(data8_InceptionV3[0][0])
data8.append(data8_Xception[0][0])
data8.append(data8_Vote[0])
data8.append(float(data8_PickOver[0]))
data8.append(data8_Probability[0])
data['Data8']=data8
print('data8_pickover:',data8_PickOver[1:])

data8_train_acc.append(data8_VGG16[0][-1])
data8_train_acc.append(data8_VGG19[0][-1])
data8_train_acc.append(data8_ResNet50[0][-1])
data8_train_acc.append(data8_InceptionV3[0][-1])
data8_train_acc.append(data8_Xception[0][-1])
data_train_acc['Data8']= data8_train_acc

data8_train_time.append(data8_VGG16[0][-2])
data8_train_time.append(data8_VGG19[0][-2])
data8_train_time.append(data8_ResNet50[0][-2])
data8_train_time.append(data8_InceptionV3[0][-2])
data8_train_time.append(data8_Xception[0][-2])
data_train_time['Data8'] = data8_train_time

#path9
data9_train_acc=[]
data9_train_time=[]
data9=[]
data9_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\VGG16_Data.npy')
data9_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\VGG19_Data.npy')
data9_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\ResNet50_Data.npy')
data9_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\InceptionV3_Data.npy')
data9_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\Xception_Data.npy')
data9_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\Vote_Data.npy')
data9_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\PickOver_Data.npy')
data9_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path9\Score_Data.npy')
data9.append(data9_VGG16[0][0])
data9.append(data9_VGG19[0][0])
data9.append(data9_ResNet50[0][0])
data9.append(data9_InceptionV3[0][0])
data9.append(data9_Xception[0][0])
data9.append(data9_Vote[0])
data9.append(float(data9_PickOver[0]))
data9.append(data9_Probability[0])
data['Data9']=data9
print('data9_pickover:',data9_PickOver[1:])

data9_train_acc.append(data9_VGG16[0][-1])
data9_train_acc.append(data9_VGG19[0][-1])
data9_train_acc.append(data9_ResNet50[0][-1])
data9_train_acc.append(data9_InceptionV3[0][-1])
data9_train_acc.append(data9_Xception[0][-1])
data_train_acc['Data9']= data9_train_acc

data9_train_time.append(data9_VGG16[0][-2])
data9_train_time.append(data9_VGG19[0][-2])
data9_train_time.append(data9_ResNet50[0][-2])
data9_train_time.append(data9_InceptionV3[0][-2])
data9_train_time.append(data9_Xception[0][-2])
data_train_time['Data9'] = data9_train_time

#path10
data10_train_acc=[]
data10_train_time=[]
data10=[]
data10_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\VGG16_Data.npy')
data10_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\VGG19_Data.npy')
data10_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\ResNet50_Data.npy')
data10_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\InceptionV3_Data.npy')
data10_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\Xception_Data.npy')
data10_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\Vote_Data.npy')
data10_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\PickOver_Data.npy')
data10_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path10\Score_Data.npy')
data10.append(data10_VGG16[0][0])
data10.append(data10_VGG19[0][0])
data10.append(data10_ResNet50[0][0])
data10.append(data10_InceptionV3[0][0])
data10.append(data10_Xception[0][0])
data10.append(data10_Vote[0])
data10.append(float(data10_PickOver[0]))
data10.append(data10_Probability[0])
data['Data10']=data10
print('data10_pickover:',data10_PickOver[1:])

data10_train_acc.append(data10_VGG16[0][-1])
data10_train_acc.append(data10_VGG19[0][-1])
data10_train_acc.append(data10_ResNet50[0][-1])
data10_train_acc.append(data10_InceptionV3[0][-1])
data10_train_acc.append(data10_Xception[0][-1])
data_train_acc['Data10']= data10_train_acc

data10_train_time.append(data10_VGG16[0][-2])
data10_train_time.append(data10_VGG19[0][-2])
data10_train_time.append(data10_ResNet50[0][-2])
data10_train_time.append(data10_InceptionV3[0][-2])
data10_train_time.append(data10_Xception[0][-2])
data_train_time['Data10'] = data10_train_time

#path11
data11_train_acc=[]
data11_train_time=[]
data11=[]
data11_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\VGG16_Data.npy')
data11_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\VGG19_Data.npy')
data11_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\ResNet50_Data.npy')
data11_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\InceptionV3_Data.npy')
data11_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\Xception_Data.npy')
data11_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\Vote_Data.npy')
data11_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\PickOver_Data.npy')
data11_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path11\Score_Data.npy')
data11.append(data11_VGG16[0][0])
data11.append(data11_VGG19[0][0])
data11.append(data11_ResNet50[0][0])
data11.append(data11_InceptionV3[0][0])
data11.append(data11_Xception[0][0])
data11.append(data11_Vote[0])
data11.append(float(data11_PickOver[0]))
data11.append(data11_Probability[0])
data['Data11']=data11
print('data11_pickover:',data11_PickOver[1:])

data11_train_acc.append(data11_VGG16[0][-1])
data11_train_acc.append(data11_VGG19[0][-1])
data11_train_acc.append(data11_ResNet50[0][-1])
data11_train_acc.append(data11_InceptionV3[0][-1])
data11_train_acc.append(data11_Xception[0][-1])
data_train_acc['Data11']= data11_train_acc

data11_train_time.append(data11_VGG16[0][-2])
data11_train_time.append(data11_VGG19[0][-2])
data11_train_time.append(data11_ResNet50[0][-2])
data11_train_time.append(data11_InceptionV3[0][-2])
data11_train_time.append(data11_Xception[0][-2])
data_train_time['Data11'] = data11_train_time

#path12
data12_train_acc=[]
data12_train_time=[]
data12=[]
data12_VGG16 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\VGG16_Data.npy')
data12_VGG19 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\VGG19_Data.npy')
data12_ResNet50 = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\ResNet50_Data.npy')
data12_InceptionV3=np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\InceptionV3_Data.npy')
data12_Xception = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\Xception_Data.npy')
data12_Vote = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\Vote_Data.npy')
data12_PickOver = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\PickOver_Data.npy')
data12_Probability = np.load(r'F:\迁移学习_openData\OurData\feature_all\path12\Score_Data.npy')
data12.append(data12_VGG16[0][0])
data12.append(data12_VGG19[0][0])
data12.append(data12_ResNet50[0][0])
data12.append(data12_InceptionV3[0][0])
data12.append(data12_Xception[0][0])
data12.append(data12_Vote[0])
data12.append(float(data12_PickOver[0]))
data12.append(data12_Probability[0])
data['Data12']=data12
print('data12_pickover:',data12_PickOver[1:])

data12_train_acc.append(data12_VGG16[0][-1])
data12_train_acc.append(data12_VGG19[0][-1])
data12_train_acc.append(data12_ResNet50[0][-1])
data12_train_acc.append(data12_InceptionV3[0][-1])
data12_train_acc.append(data12_Xception[0][-1])
data_train_acc['Data12']= data12_train_acc

data12_train_time.append(data12_VGG16[0][-2])
data12_train_time.append(data12_VGG19[0][-2])
data12_train_time.append(data12_ResNet50[0][-2])
data12_train_time.append(data12_InceptionV3[0][-2])
data12_train_time.append(data12_Xception[0][-2])
data_train_time['Data12'] = data12_train_time


print(data)
outfile =r'F:\迁移学习_openData\OurData\feature_all\PickOver_data.xls'
data.to_excel(outfile)

outfile_train_accuarcy = r'F:\迁移学习_openData\OurData\feature_all\train_accuarcy.xls'
data_train_acc.to_excel(outfile_train_accuarcy)

outfile_train_time = r'F:\迁移学习_openData\OurData\feature_all\train_time.xls'
data_train_time.to_excel(outfile_train_time)
data.T.plot()
plt.ylim(0.5,1)
plt.show()