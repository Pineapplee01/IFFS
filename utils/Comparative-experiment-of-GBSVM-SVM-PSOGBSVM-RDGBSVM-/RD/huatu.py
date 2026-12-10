import matplotlib.pyplot as plt
from pylab import *  # 支持中文

mpl.rcParams['font.sans-serif'] = ['SimHei']

names = ['0%',"5%", '10%', '15%', '20%', '25%', "30%"]
x = names
#fourclass
# y1 = [ 0.7370, 0.7023, 0.7110, 0.7370, 0.7514, 0.7832, 0.7514]
# y2 = [ 0.7225, 0.7503, 0.7515, 0.7595, 0.7676, 0.7734, 0.7673]
# y3 = [ 0.7948, 0.8165, 0.7948, 0.8006, 0.8006, 0.7734, 0.7861]
# y4 = [ 0.7124, 0.7023, 0.7081, 0.6965, 0.7110, 0.6994, 0.7182]
# y5 = [ 0.8208, 0.7934, 0.7962, 0.8150, 0.7919, 0.7803, 0.7457]
#monks-2
y1 = [ 0.6176, 0.4853, 0.5882, 0.5588, 0.4926, 0.4706, 0.5735]
y2 = [ 0.8459, 0.8506, 0.8666, 0.8368, 0.8276, 0.8298, 0.7701]
y3 = [ 0.6691, 0.7059, 0.7059, 0.6912, 0.6985, 0.7500, 0.7279]
y4 = [ 0.5735, 0.5294, 0.5809, 0.5294, 0.5294, 0.5515, 0.5147]
y5 = [ 0.6838, 0.6471, 0.6618, 0.6618, 0.6618, 0.6765, 0.5735]


# plt.plot(x, y, 'ro-')
# plt.plot(x, y1, 'bo-')
# pl.xlim(-1, 11) # 限定横轴的范围marker='o',
# pl.ylim(-1, 110) # 限定纵轴的范围marker='*'
plt.plot(x, y1,  mec='r', mfc='w', label=u'SVM')
plt.plot(x, y2,  ms=10, label=u'GBSVM(PSO)')
plt.plot(x, y3,  ms=10, label=u'GBSVM')
plt.plot(x, y4,  ms=10, label=u'RDSVM')
plt.plot(x, y5,  ms=10, label=u'RDGBSVM')
plt.legend()  # 让图例生效
plt.xticks(x, names, rotation=45)
plt.margins(0)
plt.subplots_adjust(bottom=0.12)
plt.xlabel(u"noise level")  # X轴标签
plt.ylabel("accuracy")  # Y轴标签
plt.title("monks-2")  # 标题

plt.show()