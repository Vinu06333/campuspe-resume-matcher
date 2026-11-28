import os
import hashlib
import pandas as pd
from sklearn.model_selection import GroupKFold

os.makedirs("data/processed", exist_ok=True)
label_map = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}

def make_id(text):
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()[:10]

def prepare(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates().reset_index(drop=True)
    df["resume_id"] = df["resume_text"].apply(make_id)
    df["jd_id"] = df["job_description_text"].apply(make_id)
    df["label_id"] = df["label"].map(label_map)
    df["resume_words"] = df["resume_text"].str.split().str.len()
    df["jd_words"] = df["job_description_text"].str.split().str.len()
    df["short_jd"] = (df["jd_words"] < 50).astype(int)
    return df

train = prepare("data/raw/train.csv")
test = prepare("data/raw/test.csv")

train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("train:", train.shape, "test:", test.shape)
print("short JDs (<50 words) in train:", train["short_jd"].sum())

print("\n=== 5-fold split grouped by job description ===")
gkf = GroupKFold(n_splits=5)
for i, (tr, va) in enumerate(gkf.split(train, train["label_id"], groups=train["jd_id"])):
    overlap = set(train.iloc[tr]["jd_id"]) & set(train.iloc[va]["jd_id"])
    dist = train.iloc[va]["label_id"].value_counts(normalize=True).round(2).to_dict()
    print(f"fold {i}: train={len(tr)} val={len(va)} jd_overlap={len(overlap)} val_labels={dist}")
    