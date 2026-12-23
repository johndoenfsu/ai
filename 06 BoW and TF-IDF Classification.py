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
