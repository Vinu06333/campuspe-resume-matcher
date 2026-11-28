import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

print("=== Label counts ===")
print("train:\n", train["label"].value_counts())
print("test:\n", test["label"].value_counts())

print("\n=== Missing values ===")
print(train.isnull().sum())

print("\n=== Text length (words) ===")
for col in ["resume_text", "job_description_text"]:
    words = train[col].fillna("").str.split().str.len()
    print(col, words.describe().round(0).to_dict())

print("\n=== Duplicates ===")
print("duplicate rows in train:", train.duplicated().sum())
print("unique resumes in train:", train["resume_text"].nunique())
print("unique JDs in train:", train["job_description_text"].nunique())

print("\n=== Leakage check (same text in train and test) ===")
r = set(train["resume_text"]) & set(test["resume_text"])
j = set(train["job_description_text"]) & set(test["job_description_text"])
print("resumes in both:", len(r))
print("job descriptions in both:", len(j))

train["resume_words"] = train["resume_text"].fillna("").str.split().str.len()
train.boxplot(column="resume_words", by="label")
plt.title("Resume length by label")
plt.suptitle("")
plt.savefig("reports/resume_length_by_label.png")
print("\nSaved plot to reports/resume_length_by_label.png")
