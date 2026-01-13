from fastapi import FastAPI
import pickle
import numpy as np
import re
import tensorflow as tf
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

app = FastAPI(title="Ticket Routing API")

with open("models/tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("models/labels.pkl", "rb") as f:
    labels = pickle.load(f)

model = tf.keras.models.load_model("models/ann_model")

lemm = WordNetLemmatizer()
stopword = set(stopwords.words("english"))

def preprocess_text(sentence):
    sentence = sentence.lower()
    sentence = re.sub(r'[^a-z\s]', '', sentence)
    words = sentence.split()
    words = [lemm.lemmatize(w) for w in words if w not in stopword]
    return " ".join(words)

@app.post("/predict")
def predict(payload: dict):
    text = payload["text"]

    clean = preprocess_text(text)
    X = tfidf.transform([clean]).toarray()

    probs = model.predict(X)
    idx = int(np.argmax(probs))

    return {
        "queue": labels[idx],
        "confidence": float(probs[0][idx])
    }
