import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Simple demo training data
texts = [
    "AI is a branch of computer science that focuses on intelligent systems.",
    "Artificial intelligence enables machines to learn from data.",
    "Furthermore, AI systems can analyze complex patterns efficiently.",
    "I think AI is used in many fields like health and education",
    "AI is artificial intelligence which is used for many things",
    "I wrote this answer by myself and it may not be perfect",
    "Sometimes I feel this topic is confusing but I try my best"
]

# 1 = AI, 0 = Human
labels = [1, 1, 1, 0, 0, 0, 0]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

joblib.dump(model, "authenticity_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model and vectorizer saved successfully")
