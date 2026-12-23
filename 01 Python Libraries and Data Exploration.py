import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    "Packets": [10, 20, 30, 90, 100],
    "Label": ["Normal", "Normal", "Normal", "Attack", "Attack"]
})

print(df)
print("Mean:", np.mean(df["Packets"]))

df["Code"] = LabelEncoder().fit_transform(df["Label"])
df["Label"].value_counts().plot(kind="bar")
plt.show()
