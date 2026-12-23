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
