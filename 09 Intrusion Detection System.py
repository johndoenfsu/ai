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
