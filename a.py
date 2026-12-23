from sklearn.preprocessing import MinMaxScaler
import numpy as np

X = np.array([[1., 2.], [2., 3.], [3., 4.]])
scaler = MinMaxScaler()
print(scaler.fit_transform(X))
