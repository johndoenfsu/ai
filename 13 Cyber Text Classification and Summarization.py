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
