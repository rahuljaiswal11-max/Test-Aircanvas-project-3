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


def calculate_distance(df):

    data = df[FEATURES].to_numpy()

    distances = []

    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            distances.append(
                np.linalg.norm(data[i] - data[j])
            )

    return np.mean(distances), np.max(distances)


train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("\nSIGNBRIDGE AI - TRAIN VS TEST VARIATION")
print("---------------------------------------")

for label in [
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
]:

    train_class = train[train.label == label]
    test_class = test[test.label == label]

    train_avg, train_max = calculate_distance(train_class)
    test_avg, test_max = calculate_distance(test_class)

    print(f"\n{label}")
    print("Training samples:", len(train_class))
    print("Test samples:", len(test_class))

    print("Training average:", round(train_avg, 4))
    print("Test average:", round(test_avg, 4))

    print("Training maximum:", round(train_max, 4))
    print("Test maximum:", round(test_max, 4))

print("\nComparison completed.")