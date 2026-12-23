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
