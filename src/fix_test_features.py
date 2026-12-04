
import pandas as pd
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "dataset" / "test" / "hand_landmarks_test.csv"

OUTPUT_PATH = BASE_DIR / "dataset" / "test" / "hand_landmarks_test_normalized.csv"

print("\nSIGNBRIDGE AI - TEST FEATURE NORMALIZATION")
print("==========================================")

# Load original raw test data
df = pd.read_csv(INPUT_PATH)

feature_columns = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

if not all(col in df.columns for col in feature_columns):
    raise ValueError("Unexpected feature column names!")

if df.isnull().any().any():
    raise ValueError("Missing values found!")

normalized_rows = []

# Apply EXACT training preprocessing
for _, row in df.iterrows():

    points = []

    for i in range(21):
        points.append([
            row[f"x{i}"],
            row[f"y{i}"],
            row[f"z{i}"]
        ])

    wrist = points[0]

    relative_points = [
        [
            point[0] - wrist[0],
            point[1] - wrist[1],
            point[2] - wrist[2]
        ]
        for point in points
    ]

    scale = max(
        (x*x + y*y + z*z) ** 0.5
        for x, y, z in relative_points
    )

    if scale == 0:
        raise ValueError("Invalid zero-scale hand sample!")

    features = []

    for x, y, z in relative_points:
        features.extend([
            x / scale,
            y / scale,
            z / scale
        ])

    normalized_rows.append(features)

# Create normalized dataset
normalized_df = pd.DataFrame(
    normalized_rows,
    columns=feature_columns
)

normalized_df["label"] = df["label"].values

normalized_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nOriginal dataset:", df.shape)
print("Normalized dataset:", normalized_df.shape)
print("Missing values:", normalized_df.isnull().sum().sum())

print("\nClass distribution:")
print(normalized_df["label"].value_counts())

print("\nNormalized test data saved!")
print(OUTPUT_PATH)
