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

print("\nSIGNBRIDGE AI - FEATURE STATISTICS")
print("----------------------------------")

for label in ["POSE_OPEN", "POSE_FIST", "POSE_THUMBS_UP"]:

    tr = train[train.label == label][FEATURES]
    te = test[test.label == label][FEATURES]

    train_mean = tr.mean()
    test_mean = te.mean()

    train_std = tr.std()
    test_std = te.std()

    mean_shift = (
        (test_mean - train_mean).abs()
        / (train_std + 1e-8)
    )

    std_ratio = test_std / (train_std + 1e-8)

    result = pd.DataFrame({
        "feature": FEATURES,
        "mean_shift": mean_shift.values,
        "std_ratio": std_ratio.values
    })

    result = result.sort_values(
        "mean_shift",
        ascending=False
    )

    print(f"\n{label}")
    print(result.head(10).to_string(index=False))

print("\nAnalysis completed.")