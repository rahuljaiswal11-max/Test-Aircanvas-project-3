import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "test"
    / "hand_landmarks_test_normalized.csv"
)

df = pd.read_csv(DATA_PATH)

feature_columns = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

print("\nSIGNBRIDGE AI - TEST SAMPLE VARIATION")
print("------------------------------------")

for label in df["label"].unique():

    data = df[df["label"] == label][feature_columns]

    sample_distances = []

    for i in range(len(data)):

        for j in range(i + 1, len(data)):

            distance = np.linalg.norm(
                data.iloc[i].values -
                data.iloc[j].values
            )

            sample_distances.append(distance)

    print(f"\nGesture: {label}")
    print("Samples:", len(data))
    print(
        "Average pairwise distance:",
        round(np.mean(sample_distances), 4)
    )
    print(
        "Maximum pairwise distance:",
        round(np.max(sample_distances), 4)
    )
    print(
        "Minimum pairwise distance:",
        round(np.min(sample_distances), 4)
    )

print("\nAnalysis completed.")