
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

# Finger landmark pairs:
# Index: 5 -> 8
# Middle: 9 -> 12
# Ring: 13 -> 16
# Pinky: 17 -> 20

fingers = {
    "Index": (5, 8),
    "Middle": (9, 12),
    "Ring": (13, 16),
    "Pinky": (17, 20)
}

print("\nSIGNBRIDGE AI - FINGER EXTENSION")
print("--------------------------------")

for label in sorted(df["label"].unique()):

    data = df[df["label"] == label]

    print(f"\nGESTURE: {label}")

    for finger, (base, tip) in fingers.items():

        distance = (
            data[f"y{base}"] - data[f"y{tip}"]
        ).abs()

        print(
            f"{finger:8s}: "
            f"Average vertical distance = "
            f"{distance.mean():.4f}"
        )

print("\nAnalysis completed!")
