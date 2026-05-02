import joblib

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

def predict(text, clean_func, preprocess_func):
    text = clean_func(text)
    text = preprocess_func(text)
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]