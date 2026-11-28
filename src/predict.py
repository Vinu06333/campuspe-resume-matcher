import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import analyze_pair

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
EDU_NAMES = {1: "diploma", 2: "bachelor's", 3: "master's", 4: "PhD"}

_state = {}

def _load():
    if _state:
        return _state
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    _state["bundle"] = joblib.load(os.path.join(ROOT, "models", "best_model.joblib"))
    _state["emb"] = SentenceTransformer("all-MiniLM-L6-v2")
    tf_path = os.path.join(ROOT, "models", "tfidf.joblib")
    if os.path.exists(tf_path):
        _state["tfidf"] = joblib.load(tf_path)
    else:
        train = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
        tf = TfidfVectorizer(stop_words="english", max_features=20000)
        tf.fit(pd.concat([train["resume_text"], train["job_description_text"]]).unique())
        joblib.dump(tf, tf_path)
        _state["tfidf"] = tf
    return _state

def _embed(text, chunk=200):
    s = _load()
    words = text.split()
    chunks = [" ".join(words[i:i + chunk]) for i in range(0, len(words), chunk)] or [""]
    v = s["emb"].encode(chunks, normalize_embeddings=True).mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)

def _exp_text(f):
    ry, cy = f["req_years"], f["cand_years"]
    if pd.isna(ry) and pd.isna(cy):
        return "Unknown: neither the job nor the resume states years of experience."
    if pd.isna(ry):
        return f"Job does not state required experience; resume shows about {int(cy)} years."
    if pd.isna(cy):
        return (f"Unknown: job asks for about {int(ry)} years, but no years were found in the "
                "resume. This is missing information, not a confirmed mismatch.")
    if cy >= ry:
        return f"Meets requirement: about {int(cy)} years vs {int(ry)} required."
    return f"Confirmed gap: about {int(cy)} years vs {int(ry)} required."

def _edu_text(f):
    re_, ce = f["req_edu"], f["cand_edu"]
    if pd.isna(re_) and pd.isna(ce):
        return "Unknown: no education requirement or qualification detected."
    if pd.isna(re_):
        return f"Job states no education requirement; resume shows {EDU_NAMES[int(ce)]}."
    if pd.isna(ce):
        return (f"Unknown: job asks for {EDU_NAMES[int(re_)]} or similar, but no degree was "
                "detected in the resume. This is missing information, not a confirmed mismatch.")
    if ce >= re_:
        return f"Meets requirement: {EDU_NAMES[int(ce)]} vs {EDU_NAMES[int(re_)]} required."
    return f"Confirmed gap: {EDU_NAMES[int(ce)]} vs {EDU_NAMES[int(re_)]} required."

def predict(resume, job_description):
    resume = (resume or "").strip()
    jd = (job_description or "").strip()
    warnings = []

    if not resume or not jd:
        return {"score": 0, "suitability": "Unsuitable", "confidence": 0.0,
                "matched_skills": [], "missing_mandatory_requirements": [],
                "experience_assessment": "Unknown: input is empty.",
                "qualification_assessment": "Unknown: input is empty.",
                "explanation": ["Resume or job description is empty. This result reflects "
                                "missing input, not a confirmed mismatch."],
                "warnings": ["empty input"]}

    s = _load()
    f, d = analyze_pair(resume, jd)
    f["emb_cos"] = float(_embed(resume) @ _embed(jd))
    r = s["tfidf"].transform([resume]); j = s["tfidf"].transform([jd])
    f["tfidf_cos"] = float(r.multiply(j).sum())

    X = pd.DataFrame([f])[s["bundle"]["features"]]
    p = s["bundle"]["model"].predict_proba(X)[0]
    pred = int(np.argmax(p))
    score = float(round(100 * (0.5 * p[1] + 1.0 * p[2]), 1))

    if len(resume.split()) < 50:
        warnings.append("Resume is very short; prediction may be unreliable.")
    if len(jd.split()) < 30:
        warnings.append("Job description is very short; prediction may be unreliable.")
    if not d["resume_skills_found"]:
        warnings.append("No known skills were detected in the resume (unknown, not a mismatch).")
    if f["jd_n_mand"] == 0:
        warnings.append("No known skills were detected in the job description.")

    explanation = [f"Text similarity (embedding): {f['emb_cos']:.2f}",
                   f"Probabilities: Unsuitable {p[0]:.2f}, Partial {p[1]:.2f}, Suitable {p[2]:.2f}"]
    if d["resume_skills_found"] and f["jd_n_mand"] > 0:
        explanation.append(f"Matched {int(f['mand_matched'])} of {int(f['jd_n_mand'])} "
                           "detected mandatory skills.")
    if d["missing_mandatory"]:
        explanation.append("Missing mandatory skills: " + ", ".join(d["missing_mandatory"][:8]))

    out = {"score": score, "suitability": LABELS[pred], "confidence": float(round(p.max(), 2)),
           "matched_skills": d["matched_skills"],
           "missing_mandatory_requirements": d["missing_mandatory"],
           "experience_assessment": _exp_text(f),
           "qualification_assessment": _edu_text(f),
           "explanation": explanation, "warnings": warnings}
    return json.loads(json.dumps(out))   # guarantees JSON-serializable

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
    row = df.iloc[0]
    print("True label:", row["label"])
    print(json.dumps(predict(row["resume_text"], row["job_description_text"]), indent=2))
    print("\nEmpty input test:")
    print(json.dumps(predict("", "Python developer"), indent=2))