import numpy as np
import pandas as pd

from app.config import DATASET_CSV

df = pd.read_csv(DATASET_CSV)

def pinch_dist(row):
    # columns are x0,y0,z0,x1,y1,z1,... ; data is already wrist-relative and scaled by hand size
    p4 = np.array([row["x4"], row["y4"]])
    p8 = np.array([row["x8"], row["y8"]])
    return np.linalg.norm(p4 - p8)

df["pinch_dist"] = df.apply(pinch_dist, axis=1)
sub = df[df["label"].isin(["pinch", "none"])]
print(sub.groupby(["label", "session"])["pinch_dist"].describe().round(3))
print("\noverall quantiles:")
print(sub.groupby("label")["pinch_dist"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3))