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
test_open = test[test.label == "POSE_OPEN"].copy()

mean = train_open.mean()
std = train_open.std().replace(0, 1e-8)

z_scores = (test_open[FEATURES] - mean) / std

test_open["average_absolute_z"] = (
    z_scores.abs().mean(axis=1)
)

test_open["maximum_absolute_z"] = (
    z_scores.abs().max(axis=1)
)

test_open["test_sample_number"] = np.arange(1, len(test_open) + 1)

result = test_open[
    [
        "test_sample_number",
        "average_absolute_z",
        "maximum_absolute_z"
    ]
].sort_values(
    "average_absolute_z",
    ascending=False
)

output = BASE_DIR / "dataset/test/open_test_outlier_analysis.csv"

result.to_csv(output, index=False)

print("\nSIGNBRIDGE AI - OPEN TEST OUTLIER ANALYSIS")
print("-----------------------------------------")
print(result.head(10).to_string(index=False))
print("\nSaved:", output)