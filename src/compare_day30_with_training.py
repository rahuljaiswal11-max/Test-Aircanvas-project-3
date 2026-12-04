
import pandas as pd
import numpy as np
from pathlib import Path

TRAIN_PATH = Path("dataset/raw/hand_landmarks.csv")
NEW_PATH = Path("dataset/raw/day30_new_samples.csv")

train = pd.read_csv(TRAIN_PATH)
new = pd.read_csv(NEW_PATH)

features = [f"{axis}{i}" for i in range(21)
            for axis in ["x", "y", "z"]]

labels = ["POSE_OPEN", "POSE_FIST", "POSE_THUMBS_UP"]

print("\nTRAINING vs DAY 30 COMPARISON")
print("=" * 55)

for label in labels:

    old = train[train["label"] == label][features].to_numpy(float)
    fresh = new[new["label"] == label][features].to_numpy(float)

    if len(old) < 2 or len(fresh) < 2:
        print(f"\n{label}: Not enough samples")
        continue

    old_distances = []
    new_distances = []

    for i in range(len(old)):
        for j in range(i + 1, len(old)):
            old_distances.append(
                np.mean(np.abs(old[i] - old[j]))
            )

    for i in range(len(fresh)):
        for j in range(i + 1, len(fresh)):
            new_distances.append(
                np.mean(np.abs(fresh[i] - fresh[j]))
            )

    print(f"\n{label}")
    print("Original training samples:", len(old))
    print("Day 30 samples:", len(fresh))

    print(
        "Original average variation:",
        round(np.mean(old_distances), 5)
    )

    print(
        "Day 30 average variation:",
        round(np.mean(new_distances), 5)
    )

    print(
        "Original feature mean:",
        round(np.mean(old), 5)
    )

    print(
        "Day 30 feature mean:",
        round(np.mean(fresh), 5)
    )

print("\nCOMPARISON COMPLETED")
print("No datasets were modified.")
