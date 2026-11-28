import pickle
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

bundle = joblib.load("models/best_model.joblib")
model, feats = bundle["model"], bundle["features"]
test = pd.read_csv("data/processed/test_feat.csv")
raw = pd.read_csv("data/processed/test.csv")
cache = pickle.load(open("data/processed/emb_cache.pkl", "rb"))
names = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}

proba = model.predict_proba(test[feats])
test["pred"] = proba.argmax(1)
test["conf"] = proba.max(1)
test["correct"] = test["pred"] == test["label_id"]

def mf1(d):
    return round(f1_score(d["label_id"], d["pred"], average="macro"), 3) if len(d) > 20 else None

print("=== 1. Most confident WRONG predictions ===")
wrong = test[~test.correct].sort_values("conf", ascending=False).head(8)
for i, r in wrong.iterrows():
    print(f"\n#{i} true={names[r.label_id]} pred={names[r.pred]} conf={r.conf:.2f}")
    print(f"  mand_coverage={r.mand_coverage}  jd_n_mand={r.jd_n_mand}  res_n_skills={r.res_n_skills}"
          f"  exp_gap={r.exp_gap}  emb_cos={r.emb_cos:.2f}")
    print("  JD    :", raw.loc[i, "job_description_text"][:150].replace("\n", " "))
    print("  RESUME:", raw.loc[i, "resume_text"][:150].replace("\n", " "))

print("\n=== 2. Performance by pseudo job category (KMeans on JD embeddings) ===")
jd_ids = test["jd_id"].unique()
km = KMeans(n_clusters=6, random_state=42, n_init=10).fit(np.array([cache[j] for j in jd_ids]))
test["jd_cluster"] = test["jd_id"].map(dict(zip(jd_ids, km.labels_)))
for c, d in test.groupby("jd_cluster"):
    sample = raw.loc[d.index[0], "job_description_text"][:70].replace("\n", " ")
    print(f"cluster {c}: n={len(d):4d} macroF1={mf1(d)} acc={d.correct.mean():.2f} | e.g. {sample}")

print("\n=== 3. Missing information slices ===")
slices = {"mand_coverage known": test.mand_coverage.notna(), "mand_coverage UNKNOWN": test.mand_coverage.isna(),
          "JD has 0 skills detected": test.jd_n_skills == 0, "JD has 1+ skills": test.jd_n_skills > 0,
          "exp_gap known": test.exp_gap.notna(), "exp_gap UNKNOWN": test.exp_gap.isna()}
for k, m in slices.items():
    d = test[m]
    print(f"{k:26s} n={len(d):4d} macroF1={mf1(d)} acc={d.correct.mean():.2f}")

print("\n=== 4. Confidence vs accuracy ===")
test["bin"] = pd.cut(test.conf, [0, 0.4, 0.5, 0.6, 1.0])
print(test.groupby("bin", observed=True).correct.agg(["count", "mean"]).round(2))

print("\n=== 5. Resume-level shortcut check ===")
print("Share of test resumes whose label rate is extreme (>=80% one class):")
g = test.groupby("resume_id").label_id.agg(["count", lambda s: s.value_counts(normalize=True).max()])
g.columns = ["n", "top_share"]
g = g[g.n >= 3]
print(f"{(g.top_share >= 0.8).mean():.2f} of {len(g)} resumes with 3+ rows")