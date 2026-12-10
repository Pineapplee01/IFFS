import pandas as pd
import matplotlib.pyplot as plt



pickover_file = r'F:\迁移学习_openData\OurData\feature_all\PickOver_data.xls'

data = pd.read_excel(pickover_file)
color = ['coral','blue','orange','purple','green','black','red']
type1=['o','u']
plt.figure(figsize=(7,5))
plt.xticks(range(len(data.T.index)), ['Data1','','Data3','','Data5','','Data7','','Data9','','Data11'])
# plt.plot(data.T['vote'], 'cx--', data.T['vote'], 'mo:', data.T['vote'], 'kp-.',data.T['vote'], 'cx--', data.T['vote'], 'mo:', data.T['vote'], 'kp-.')
# data.T.plot(color=color,label=type)
data = data.T

plt.plot(list(data['VGG16']),'-^c',label='VGG16')
plt.plot(list(data['VGG19']),'->k',label='VGG19')
plt.plot(list(data['ResNet50']),'-xy',label='ResNet50')
plt.plot(list(data['InceptionV3']),'-<b',label='InceptionV3')
plt.plot(list(data['Xception']),'-*m',label='Xception')
plt.plot(list(data['Vote']),'-pr',label='Vote')
plt.plot(list(data['PickOver']),'-pg',label='PickOver')
plt.plot(list(data['Probability']),'-pm',label='Probability')
# data.T['VGG16'].plot(color='orange')
# data.T['VGG16'].plot(color='yellow')
# data.T['ResNet50'].plot(color='green')
# data.T['InceptionV3'].plot(color='black')
# data.T['Xception'].plot(color='blue')
plt.ylim([0.55,1])
plt.legend()
# plt.title('All Models\' Performance On All Data Sets ' )
plt.xlabel('Data Sets')
plt.ylabel('Result')
plt.show()