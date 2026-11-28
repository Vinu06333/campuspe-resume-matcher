# Error Analysis

Model: Random Forest (test macro-F1 0.434). Cases come from the most confident wrong predictions on the test set.

## Five failure cases

1. Test row 1548 (true Good Fit, predicted No Fit, conf 0.82)
   - Job: Heroku Software Engineer II. Only 3 mandatory skills detected, none found in the resume (mand_coverage 0.0), though the resume had 14 skills and 8 extra years of experience.
   - Likely cause: exact-match skill extraction cannot see related or differently worded skills, so a strong candidate looks like a hard mismatch.
   - Fix: expand skill vocabulary and synonyms. Target: raise macro-F1 on rows with mand_coverage = 0 and measure the change.

2. Test row 962 (true Potential Fit, predicted No Fit, conf 0.75)
   - Resume is a Sales Associate; job is software engineering. The model's prediction looks reasonable, the label looks doubtful.
   - Likely cause: label noise in the source dataset (labels are not real hiring decisions).
   - Fix: manually re-label about 50 pairs and report agreement with the dataset labels.

3. Test row 1180 (true Potential Fit, predicted No Fit, conf 0.82)
   - Job is a finance reconciliation role; only 2 mandatory skills were detected, none matched. The resume also has malformed dates ("10/2019 to 06/2019"), which makes experience unreliable (exp_gap 4.0).
   - Likely cause: domain not covered by the skill list, plus date noise.
   - Fix: ignore date ranges where end is before start; add domain skills. Target: cut the share of unknown/incorrect exp_gap.

4. Test rows 98 and 279 (true No Fit, predicted Potential Fit, conf 0.71 and 0.69)
   - Job descriptions had 0 detected skills (mand_coverage unknown). The model has little skill signal and falls back on similarity and other weak features.
   - Evidence: macro-F1 on rows where the JD has 0 detected skills is 0.237 (n=147), versus 0.437 when skills are detected.
   - Fix: data-driven skill discovery from job texts. Target: macro-F1 of at least 0.33 on this slice.

5. Test row 965 (true Potential Fit, predicted No Fit, conf 0.69)
   - Resume: 13 years of experience and 22 skills, but mand_coverage only 0.33. A positive experience gap was outweighed by low skill coverage.
   - Likely cause: the model over-relies on skill coverage, which is itself noisy.
   - Fix: add related-skill matching and check feature importance after the change.

## Performance across groups

Job clusters (KMeans on job embeddings, test set):
- Cluster 0: n=327, macro-F1 0.371
- Cluster 1: n=287, macro-F1 0.388
- Cluster 2: n=760, macro-F1 0.422
- Cluster 3: n=79, macro-F1 0.650 (small sample, not reliable)
- Cluster 4: n=146, macro-F1 0.367
- Cluster 5: n=160, macro-F1 0.488

Missing-information slices:
- Mandatory coverage known: 0.434. Unknown: 0.365.
- JD has 1+ skills detected: 0.437. JD has 0 skills: 0.237.
- Experience gap known: 0.446. Unknown: 0.408.

Confidence vs accuracy:
- conf 0.4 to 0.5: accuracy 0.38 (n=834)
- conf 0.5 to 0.6: accuracy 0.52 (n=317)
- conf above 0.6: accuracy 0.83 (n=183)

Resume shortcut check: 13% of test resumes with 3+ rows have 80%+ one class, close to what chance gives, so there is no strong evidence of resume memorization.

## Recommended measurable improvements

1. Expand skill extraction with synonyms and a vocabulary built from the job texts. Success: macro-F1 on the zero-skill-JD slice rises from 0.237 to 0.33 or more.
2. Flag predictions with confidence below 0.5 as uncertain. Report accuracy and coverage at that threshold.
3. Fix date parsing for experience. Success: smaller share of unknown or wrong exp_gap (currently 44% unknown).
4. Re-label about 50 pairs by hand to estimate label noise.
5. Report per-cluster results with confidence intervals, since some clusters are small.