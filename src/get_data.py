from datasets import load_dataset

ds = load_dataset("cnamuangtoun/resume-job-description-fit")
print(ds)

for split in ds:
    df = ds[split].to_pandas()
    df.to_csv(f"data/raw/{split}.csv", index=False)
    print(split, df.shape)

print(df.columns.tolist())
print(df["label"].value_counts())