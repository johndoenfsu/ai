import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

data = [[10], [11], [12], [13], [14], [100]]
X = StandardScaler().fit_transform(data)

km = KMeans(n_clusters=2, n_init=10, random_state=42)
print("Clusters:", km.fit_predict(X))

dist = km.transform(X).min(axis=1)

m = IsolationForest(contamination=0.2, random_state=42)
p = m.fit_predict(X)

for i in range(len(X)):
    if p[i] == -1 or dist[i] > np.percentile(dist, 80):
        print("Suspicious:", data[i])
