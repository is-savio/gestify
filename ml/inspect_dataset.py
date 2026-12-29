import pandas as pd

from app.config import DATASET_CSV

df = pd.read_csv(DATASET_CSV)
print("shape:", df.shape)                       # (rows, 2 + 63)
print("\nsamples per label:\n", df["label"].value_counts())
print("\nsamples per label per session:\n", pd.crosstab(df["label"], df["session"]))
print("\nany NaN?", df.isna().any().any())
print("\nwrist columns (should be all 0):", df[["x0", "y0", "z0"]].abs().max().to_dict())