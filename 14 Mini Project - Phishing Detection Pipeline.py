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
