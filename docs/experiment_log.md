# Experiment Log

## Exp 1: Baseline (similarity + 2 thresholds, tuned on train)
- TF-IDF cosine: train macro-F1 0.424, test macro-F1 0.365
- Embedding cosine (all-MiniLM-L6-v2): train 0.401, test 0.383
- Chance level is about 0.33. Weak signal. Potential Fit and Good Fit F1 is about 0.25-0.29.
- Conclusion: similarity alone is not enough. Next: skill, experience, education features.
## Exp 2: Features + 3 models (5-fold CV grouped by job description)
- Logistic Regression: CV 0.408, train 0.476, test 0.394
- Random Forest: CV 0.417, train 0.757, test 0.434 (selected by CV)
- LightGBM: CV 0.414, train 0.769, test 0.427
- Models are statistically tied (CV std about 0.03). RF and LGBM overfit (train 0.76 vs CV 0.42).
- Ablation (CV): similarity only 0.403, skills only 0.402, exp+edu only 0.398, sim+skills 0.421, all 0.417
- Concern: only 642 unique resumes shared across train/test, so resume-level shortcuts are possible.
- Labels look noisy: Potential Fit has higher mandatory skill coverage than Good Fit.