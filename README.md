# CampusPe Resume - Job Suitability Matcher

Given a resume and a job description (plain text or PDF resume), predicts a matching score (0-100), a suitability class (Suitable / Partially Suitable / Unsuitable), matched skills, missing mandatory requirements, experience and qualification assessment, and an explanation.

## Setup

```
python -m venv venv
venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

The first run downloads the free embedding model `all-MiniLM-L6-v2` (internet needed once). No paid APIs are used.

## Run the UI

```
streamlit run app.py
```

Paste resume text or upload a PDF, paste a job description, click "Check suitability".

## Use from Python

```
import sys; sys.path.insert(0, "src")
from predict import predict
result = predict(resume_text, job_description_text)   # JSON-serializable dict
```

Output keys: score, suitability, confidence, matched_skills, missing_mandatory_requirements, experience_assessment, qualification_assessment, explanation, warnings.

The trained model (models/best_model.joblib) and TF-IDF vectorizer (models/tfidf.joblib) are included, so predict() works without retraining.

## Reproduce training from scratch

Run in this order from the project root:

```
python src/get_data.py        # downloads dataset from Hugging Face into data/raw
python src/eda.py             # data checks and plot
python src/prepare.py         # cleaning, ids, job-grouped split check
python src/baseline.py        # similarity baseline + cached embeddings
python src/features.py        # feature engineering
python src/train.py           # 3 models, CV, ablation, saves best model
python src/error_analysis.py  # error analysis
```

Random seeds are fixed (42) where models use randomness.

## Score meaning

score = 100 x (0.5 x P(Partially Suitable) + 1.0 x P(Suitable)), using the model's class probabilities.
It is a confidence-weighted blend of the model's output. It is NOT a probability of being hired.
Approximate reading: below 35 leans Unsuitable, 35-65 uncertain or partial, above 65 leans Suitable. These bands are a rough guide only.

"Unknown" vs "confirmed mismatch": if the resume or job does not state years, education or skills, the feature is left empty (not zero), and the output says "Unknown". Only a detected requirement that is clearly not met is called a confirmed gap.

## Method summary

- Data: Hugging Face dataset cnamuangtoun/resume-job-description-fit (resume text, job text, label No Fit / Potential Fit / Good Fit). See docs/dataset.md.
- Features: embedding and TF-IDF similarity, mandatory vs preferred skill coverage (rule-based skill extraction), experience years gap, education level gap, text lengths.
- Models compared: similarity-threshold baseline, Logistic Regression, Random Forest, LightGBM.
- Validation: 5-fold CV grouped by job description, so no job appears in both train and validation.
- Selected by CV (not test): Random Forest. Test macro-F1 0.434 (baseline 0.383).

Details: docs/experiment_log.md, docs/error_analysis.md, docs/critical_thinking.md.

## Assumptions

- Dataset labels are treated as ground truth, but they are not real hiring decisions.
- Skills are detected from a fixed list of about 250 skills with simple aliases.
- Years of experience are estimated from "N years" phrases and year ranges in the resume.

## Limitations

1. Labels are noisy and data has little variety (642 unique resumes, 280 unique jobs).
2. Skill extraction is exact-match and misses many skills; macro-F1 is 0.237 when no skills are detected in the job description.
3. Modest accuracy (test macro-F1 0.434). Tree models overfit (train 0.76 vs CV 0.42), and the three models are statistically tied.
4. The same resumes appear in train and test (with different jobs); job descriptions do not overlap.
5. English text only. Scanned (image) PDFs are not supported.

## AI usage disclosure

I used Claude (Anthropic) as an assistant for planning the approach, drafting code and documentation, and debugging. I ran all code myself, checked the outputs, and the numbers in the documents come from my own runs.