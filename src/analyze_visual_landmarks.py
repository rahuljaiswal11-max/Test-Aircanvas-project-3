
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

CSV_PATH = (
    BASE_DIR
    / "dataset"
    / "visual_test"
    / "visual_test_landmarks.csv"
)

df = pd.read_csv(CSV_PATH)

feature_columns = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

print("\nSIGNBRIDGE AI - LANDMARK ANALYSIS")
print("---------------------------------")

print("\nDataset shape:", df.shape)

print("\nGesture sample counts:")
print(df["label"].value_counts())

print("\nAVERAGE LANDMARK COORDINATES")

for label in sorted(df["label"].unique()):
    class_data = df[df["label"] == label]

    print(f"\nGESTURE: {label}")

    averages = class_data[feature_columns].mean()

    for i in range(21):
        x = averages[f"x{i}"]
        y = averages[f"y{i}"]
        z = averages[f"z{i}"]

        print(
            f"Landmark {i:02d}: "
            f"x={x:.4f}, "
            f"y={y:.4f}, "
            f"z={z:.4f}"
        )

print("\nAnalysis completed!")
