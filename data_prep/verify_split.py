# data_prep/verify_split.py
# Quick checks that preprocessing produced the right files and a sensible split.

import numpy as np    # loads the .npy arrays
import pandas as pd   # reads the metadata CSV

# Check A: array shapes
for name in ["train", "val", "test"]:
    X = np.load(f"data/processed/features/X_{name}.npy")   # feature matrix
    y = np.load(f"data/processed/features/y_{name}.npy")   # labels
    print(name, X.shape, y.shape)

# Check B: class share (%) in each split
df = pd.read_csv("data/processed/metadata_splits.csv")
counts = pd.crosstab(df["class_id"], df["split"])          # crops per class per split
percent = (counts / counts.sum() * 100).round(1)           # convert to % of each split
print("\nClass share (%) per split:")
print(percent)
