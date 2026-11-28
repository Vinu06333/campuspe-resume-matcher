import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from lightgbm import LGBMClassifier

os.makedirs("models", exist_ok=True)
train = pd.read_csv("data/processed/train_feat.csv")
test = pd.read_csv("data/processed/test_feat.csv")

ALL = [c for c in train.columns if c not in ("resume_id", "jd_id", "label_id")]
SIM = ["emb_cos", "tfidf_cos"]
SKILL = ["jd_n_skills", "jd_n_mand", "jd_n_pref", "res_n_skills", "mand_matched", "mand_missing",
         "mand_coverage", "pref_coverage", "all_coverage", "skill_jaccard"]
EXPEDU = ["req_years", "cand_years", "exp_gap", "req_edu", "cand_edu", "edu_gap"]

def imp():
    return SimpleImputer(strategy="median", add_indicator=True)  # keeps "unknown" as its own signal

MODELS = {
    "logreg": lambda: make_pipeline(imp(), StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": lambda: make_pipeline(imp(),
                RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                class_weight="balanced", n_jobs=-1, random_state=42)),
    "lightgbm": lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                class_weight="balanced", random_state=42, verbose=-1),
}

def cv_score(make, feats):
    X, y, g = train[feats], train["label_id"], train["jd_id"]
    scores = []
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups=g):
        m = make()
        m.fit(X.iloc[tr], y.iloc[tr])
        scores.append(f1_score(y.iloc[va], m.predict(X.iloc[va]), average="macro"))
    return np.mean(scores), np.std(scores)

print("=== Model comparison (all features) ===")
results, fitted = {}, {}
for name, make in MODELS.items():
    cv_m, cv_s = cv_score(make, ALL)
    m = make()
    m.fit(train[ALL], train["label_id"])
    tr_f1 = f1_score(train["label_id"], m.predict(train[ALL]), average="macro")
    te_f1 = f1_score(test["label_id"], m.predict(test[ALL]), average="macro")
    results[name], fitted[name] = (cv_m, te_f1), m
    print(f"{name:14s} CV {cv_m:.3f} (+/-{cv_s:.3f})  train {tr_f1:.3f}  test {te_f1:.3f}")

best = max(results, key=lambda k: results[k][0])   # pick by CV, NOT by test
print("\nBest by CV:", best)

print("\n=== Ablation (best model, which features matter) ===")
sets = {"similarity only": SIM, "skills only": SKILL, "exp+edu only": EXPEDU,
        "similarity + skills": SIM + SKILL, "all features": ALL}
for label, feats in sets.items():
    cv_m, _ = cv_score(MODELS[best], feats)
    m = MODELS[best]()
    m.fit(train[feats], train["label_id"])
    te = f1_score(test["label_id"], m.predict(test[feats]), average="macro")
    print(f"{label:20s} CV {cv_m:.3f}  test {te:.3f}")

pred = fitted[best].predict(test[ALL])
print("\n=== Final test report:", best, "===")
print(classification_report(test["label_id"], pred,
      target_names=["No Fit", "Potential Fit", "Good Fit"], zero_division=0))
print("Confusion matrix (rows=true, cols=predicted):")
print(confusion_matrix(test["label_id"], pred))

joblib.dump({"model": fitted[best], "features": ALL, "name": best}, "models/best_model.joblib")
print("\nSaved models/best_model.joblib")