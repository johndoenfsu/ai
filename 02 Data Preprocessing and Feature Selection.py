import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif

df = pd.DataFrame({
    "Size": [10, 12, None, 15, 80, 90, 85, 95],
    "Port": [80, 443, 22, 80, 22, 80, 443, 22],
    "Label": [0, 0, 0, 0, 1, 1, 1, 1]
})

df["Size"] = df["Size"].fillna(13)
X = pd.get_dummies(df[["Size", "Port"]], columns=["Port"])
y = df["Label"]

a, b, c, d = train_test_split(X, y, test_size=0.25,
                              random_state=42, stratify=y)

s = MinMaxScaler()
a, b = s.fit_transform(a), s.transform(b)

f = SelectKBest(f_classif, k=2).fit(a, c)
print("Features:", X.columns[f.get_support()])

y.value_counts().plot(kind="bar")
plt.show()
pd.Series(f.scores_, index=X.columns).plot(kind="bar")
plt.show()
