# MSCS26-PC-103L: All 14 practicals

# %% 01 Python Libraries and Data Exploration
print("\nExperiment 01: Python Libraries and Data Exploration")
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


# %% 02 Data Preprocessing and Feature Selection
print("\nExperiment 02: Data Preprocessing and Feature Selection")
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


# %% 03 Baseline Classifier and Evaluation
print("\nExperiment 03: Baseline Classifier and Evaluation")
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_auc_score

X, y = make_classification(random_state=42)
a, b, c, d = train_test_split(X, y, test_size=0.2,
                              random_state=42, stratify=y)

m = DecisionTreeClassifier()
m.fit(a, c)
p = m.predict(b)

print("Accuracy:", m.score(b, d))
print(confusion_matrix(d, p))
print(classification_report(d, p))
print("ROC-AUC:", roc_auc_score(d, m.predict_proba(b)[:, 1]))


# %% 04 Comparison of ML Algorithms
print("\nExperiment 04: Comparison of ML Algorithms")
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
a, b, c, d = train_test_split(X, y, test_size=0.2,
                              random_state=42)

models = [DecisionTreeClassifier(), RandomForestClassifier(),
          SVC(), GaussianNB(), KNeighborsClassifier()]

for m in models:
    m.fit(a, c)
    print(type(m).__name__, m.score(b, d))


# %% 05 Phishing Detection
print("\nExperiment 05: Phishing Detection")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

urls = ["https://shop%d.example" % i for i in range(10)]
urls += ["http://fake%d.example/login" % i for i in range(10)]

X = [[len(u), u.count("."), int(u.startswith("https://"))]
     for u in urls]
y = [0]*10 + [1]*10

a, b, c, d = train_test_split(X, y, test_size=0.2,
                              random_state=42, stratify=y)

m = RandomForestClassifier()
m.fit(a, c)

print("Accuracy:", m.score(b, d))
print("Predictions:", m.predict(b))


# %% 06 BoW and TF-IDF Classification
print("\nExperiment 06: BoW and TF-IDF Classification")
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

train = ["safe login", "safe traffic", "normal login",
         "malware attack", "malware detected", "attack detected"]
y = [0, 0, 0, 1, 1, 1]

test = ["safe traffic", "malware login", "normal traffic"]
target = [0, 1, 0]

for v in [CountVectorizer(), TfidfVectorizer()]:
    a = v.fit_transform(train)
    b = v.transform(test)

    for m in [MultinomialNB(), SVC(), LogisticRegression()]:
        m.fit(a, y)
        p = m.predict(b)

        print(type(v).__name__, type(m).__name__)
        print("Accuracy:", m.score(b, target))
        print("Errors:", [t for t, x, z in zip(test, p, target)
                          if x != z])


# %% 07 Malware Classification
print("\nExperiment 07: Malware Classification")
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=200, n_features=4)

df = pd.DataFrame(X)
df["Label"] = y
df = df.dropna().drop_duplicates()

X = df.drop("Label", axis=1)
y = df["Label"]

a, b, c, d = train_test_split(X, y, test_size=0.2)

m = RandomForestClassifier()
m.fit(a, c)

print("Accuracy:", m.score(b, d))
print("Predictions:", m.predict(b))


# %% 08 Malware Model Evaluation
print("\nExperiment 08: Malware Model Evaluation")
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

X, y = make_classification(n_features=5, random_state=42)
a, b, c, d = train_test_split(X, y, test_size=0.2)

m = RandomForestClassifier()
m.fit(a, c)
p = m.predict(b)

print(classification_report(d, p))
tn, fp, fn, tp = confusion_matrix(d, p, labels=[0, 1]).ravel()

print("False alarms:", fp)
print("Missed attacks:", fn)
print("Gini:", m.feature_importances_)
print("Permutation:", permutation_importance(m, b, d).importances_mean)


# %% 09 Intrusion Detection System
print("\nExperiment 09: Intrusion Detection System")
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_classes=3, n_informative=3,
                           random_state=42)

for target in [y != 0, y]:
    a, b, c, d = train_test_split(X, target, test_size=0.2)

    m = RandomForestClassifier()
    m.fit(a, c)

    print("Accuracy:", m.score(b, d))


# %% 10 Anomaly Detection
print("\nExperiment 10: Anomaly Detection")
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


# %% 11 Log Analysis and Anomaly Detection
print("\nExperiment 11: Log Analysis and Anomaly Detection")
import pandas as pd

df = pd.DataFrame({
    "Time": pd.date_range("2026-01-01", periods=10, freq="min"),
    "IP": ["192.0.2.1"]*4 + ["192.0.2.2"]*6,
    "Event": ["Failed"]*4 + ["Connect"]*6,
    "Port": [22]*4 + [21, 22, 23, 25, 80, 443]
})

failed = df[df["Event"] == "Failed"]
count = failed.groupby("IP").size()
ports = df.groupby("IP")["Port"].nunique()

print("Repeated Failures:", count[count > 3])
print("Port Scanning:", ports[ports > 5])

ips = count[count > 3].index.union(ports[ports > 5].index)
result = df[df["IP"].isin(ips)]

print(result)
result.to_csv("anomalies.csv", index=False)


# %% 12 Threat Report and IOC Extraction
print("\nExperiment 12: Threat Report and IOC Extraction")
import re

text = """Emotet detected at 192.0.2.1
https://example.test CVE-2024-12345
0123456789abcdef0123456789abcdef"""

text = " ".join(text.split())

patterns = {
    "IP": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
    "Domain": r'[\w.-]+\.[a-zA-Z]{2,}',
    "URL": r'https?://\S+',
    "Hash": r'\b(?:[a-fA-F0-9]{32}|[a-fA-F0-9]{40}|[a-fA-F0-9]{64})\b',
    "CVE": r'CVE-\d{4}-\d+',
    "Entity": r'Emotet|WannaCry|Microsoft'
}

with open("ioc.txt", "w") as f:
    for name, pattern in patterns.items():
        result = re.findall(pattern, text)
        print(name, result)
        f.write(name + ": " + str(result) + "\n")


# %% 13 Cyber Text Classification and Summarization
print("\nExperiment 13: Cyber Text Classification and Summarization")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

refs = ["fake email steals password",
        "malware infects computer",
        "traffic floods server"]

labels = ["Phishing", "Malware", "DDoS"]
text = "Fake email steals password. User reported it."

v = TfidfVectorizer()
X = v.fit_transform(refs + [text])

s = cosine_similarity(X[-1], X[:-1])
i = s.argmax()

sentences = text.split(". ")
S = v.transform(sentences)
rank = cosine_similarity(S, X[i])

print("Category:", labels[i])
print("Summary:", sentences[rank.argmax()])


# %% 14 Mini Project - Phishing Detection Pipeline
print("\nExperiment 14: Mini Project - Phishing Detection Pipeline")
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

urls = ["https://shop%d.example" % i for i in range(20)]
urls += ["http://fake%d.example/login" % i for i in range(20)]

y = [0]*20 + [1]*20

a, b, c, d = train_test_split(urls, y, test_size=0.2,
                              random_state=42, stratify=y)

m = make_pipeline(
    TfidfVectorizer(analyzer="char"),
    LogisticRegression()
)

m.fit(a, c)

print("Accuracy:", m.score(b, d))
print("Predictions:", m.predict(b))


