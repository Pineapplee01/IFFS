import pandas as pd
import numpy as np
# val_accuarcy1 = np.load('tra_accuarcy1.npy')
# val_accuarcy2 = np.load('tra_accuarcy2.npy')
# data = pd.DataFrame()
# data['The original algorithm'] = np.mat(val_accuarcy1).flatten().tolist()[0]
# data['Our algorithm'] = np.mat(val_accuarcy2).flatten().tolist()[0]
# import matplotlib.pyplot as plt
#
# data.plot()
# plt.show()

val_accuarcy1 = np.load('val_accuarcy2.npy')
val_accuarcy2 = np.load('tra_accuarcy2.npy')

print(val_accuarcy1.argmax())
print(val_accuarcy2.argmax())