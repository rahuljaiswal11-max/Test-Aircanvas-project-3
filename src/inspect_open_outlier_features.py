import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "dataset/raw/hand_landmarks.csv"
TEST_PATH = BASE_DIR / "dataset/test/hand_landmarks_test_normalized.csv"

FEATURES = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

train_open = train[train.label == "POSE_OPEN"][FEATURES]
test_open = test[test.label == "POSE_OPEN"][FEATURES]

mean = train_open.mean()
std = train_open.std().replace(0, 1e-8)

z_scores = (test_open[FEATURES] - mean) / std

for sample_number in [36, 38, 27]:

    row = z_scores.iloc[sample_number - 1]

    print(f"\nSAMPLE {sample_number}")
    print("-" * 35)

    top = row.abs().sort_values(ascending=False).head(10)

    for feature in top.index:
        print(
            feature,
            "Z-score:",
            round(row[feature], 4)
        )

print("\nInspection completed.")