import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

# ---------- embeddings (cached so it only runs once) ----------
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text, chunk=200):
    words = text.split()
    chunks = [" ".join(words[i:i + chunk]) for i in range(0, len(words), chunk)] or [""]
    e = model.encode(chunks, normalize_embeddings=True)
    v = e.mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)

cache_path = "data/processed/emb_cache.pkl"
cache = pickle.load(open(cache_path, "rb")) if os.path.exists(cache_path) else {}

for df in (train, test):
    for id_col, text_col in [("resume_id", "resume_text"), ("jd_id", "job_description_text")]:
        uniq = df.drop_duplicates(id_col)[[id_col, text_col]]
        for i, t in uniq.itertuples(index=False):
            if i not in cache:
                cache[i] = embed(t)
                if len(cache) % 100 == 0:
                    print("embedded", len(cache))
pickle.dump(cache, open(cache_path, "wb"))

def emb_cos(df):
    return np.array([cache[r] @ cache[j] for r, j in zip(df["resume_id"], df["jd_id"])])

# ---------- tf-idf (fit on TRAIN only to avoid leakage) ----------
tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
tfidf.fit(pd.concat([train["resume_text"], train["job_description_text"]]).unique())

def tfidf_cos(df):
    R = tfidf.transform(df["resume_text"])
    J = tfidf.transform(df["job_description_text"])
    return np.asarray(R.multiply(J).sum(axis=1)).ravel()

for df in (train, test):
    df["emb_cos"] = emb_cos(df)
    df["tfidf_cos"] = tfidf_cos(df)

train[["resume_id", "jd_id", "emb_cos", "tfidf_cos"]].to_csv("data/processed/train_sim.csv", index=False)
test[["resume_id", "jd_id", "emb_cos", "tfidf_cos"]].to_csv("data/processed/test_sim.csv", index=False)

# ---------- baseline: two thresholds chosen on TRAIN ----------
def predict(x, t1, t2):
    return np.where(x < t1, 0, np.where(x < t2, 1, 2))

for feat in ["tfidf_cos", "emb_cos"]:
    x, y = train[feat].values, train["label_id"].values
    grid = np.linspace(x.min(), x.max(), 60)
    best_f, best_t = -1, None
    for t1 in grid:
        for t2 in grid:
            if t2 > t1:
                f = f1_score(y, predict(x, t1, t2), average="macro")
                if f > best_f:
                    best_f, best_t = f, (t1, t2)
    pred = predict(test[feat].values, *best_t)
    print(f"\n===== Baseline using {feat} =====")
    print("thresholds:", [round(t, 3) for t in best_t])
    print("train macro-F1:", round(best_f, 3))
    print("test  macro-F1:", round(f1_score(test["label_id"], pred, average="macro"), 3))
    print(classification_report(test["label_id"], pred,
          target_names=["No Fit", "Potential Fit", "Good Fit"], zero_division=0))