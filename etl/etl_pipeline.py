import pandas as pd
import re
import pickle
import os
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

lemm = WordNetLemmatizer()
stopword = set(stopwords.words("english"))

def load_data(path):
    return pd.read_csv(path)

def preprocess_text(sentence):
    sentence = sentence.lower()
    sentence = re.sub(r'[^a-z\s]', '', sentence)
    words = sentence.split()
    words = [lemm.lemmatize(w) for w in words if w not in stopword]
    return " ".join(words)

def pre_processing(df):
    df = df[['Body', 'queue']].copy()
    df['clean_body'] = df['Body'].astype(str).apply(preprocess_text)
    return df[['clean_body', 'queue']]

def filter_top_classes(df):
    top_classes = ["Technical Support", "Product Support", "Customer Service"]
    return df[df["queue"].isin(top_classes)]

def encode_target(df):
    encoder = OneHotEncoder(sparse_output=False)
    y_ohe = encoder.fit_transform(df[['queue']])

    y_ohe_df = pd.DataFrame(
        y_ohe,
        columns=encoder.get_feature_names_out(['queue'])
    )

    return df['clean_body'], y_ohe_df, encoder

def split_data(X, y):
    return train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y.values.argmax(axis=1)
    )

def apply_tfidf(x_train, x_test):
    tfidf = TfidfVectorizer(
    max_features=12000,
    ngram_range=(1,3),
    min_df=3,
    max_df=0.8,
    sublinear_tf=True
)


    X_train_vec = tfidf.fit_transform(x_train)
    X_test_vec  = tfidf.transform(x_test)

    return X_train_vec, X_test_vec, tfidf



df = load_data("data/data.csv")
df = pre_processing(df)
df = filter_top_classes(df)

X_text, y_ohe, encoder = encode_target(df)
X_train, X_test, y_train, y_test = split_data(X_text, y_ohe)

X_train_vec, X_test_vec, tfidf = apply_tfidf(X_train, X_test)

os.makedirs("models", exist_ok=True)

with open("models/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("models/encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

with open("models/labels.pkl", "wb") as f:
    pickle.dump(y_ohe.columns.tolist(), f)

print("ETL completed & pickle files saved")
