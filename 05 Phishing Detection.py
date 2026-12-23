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
