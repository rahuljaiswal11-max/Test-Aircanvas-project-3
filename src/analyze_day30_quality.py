
import pandas as pd
import numpy as np
from pathlib import Path

PATH = Path("dataset/raw/day30_new_samples.csv")

df = pd.read_csv(PATH)

feature_cols = [
    c for c in df.columns if c != "label"
]

print("\nSIGNBRIDGE AI - DAY 30 QUALITY REPORT")
print("=" * 45)

print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. CLASS DISTRIBUTION")
print(df["label"].value_counts())

print("\n3. FEATURE RANGE CHECK")
features = df[feature_cols]

print("Minimum:", features.min().min())
print("Maximum:", features.max().max())
print("Mean:", features.mean().mean())
print("Standard deviation:", features.std().mean())

print("\n4. CLASS-WISE FEATURE VARIATION")

for label, group in df.groupby("label"):

    values = group[feature_cols].to_numpy(
        dtype=float
    )

    pairwise = []

    for i in range(len(values)):
        for j in range(i + 1, len(values)):

            pairwise.append(
                np.mean(np.abs(values[i] - values[j]))
            )

    print(
        f"{label}: "
        f"Average pairwise difference = "
        f"{np.mean(pairwise):.5f}"
    )

print("\n5. MISSING VALUES")
print(df.isna().sum().sum())

print("\n6. EXACT DUPLICATES")
print(df.duplicated().sum())

print("\n7. NON-FINITE VALUES")
print(
    np.isfinite(
        features.to_numpy(dtype=float)
    ).all()
)

print("\nQUALITY ANALYSIS COMPLETED")
