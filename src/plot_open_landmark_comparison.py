import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "dataset/raw/hand_landmarks.csv"
TEST_PATH = BASE_DIR / "dataset/test/hand_landmarks_test_normalized.csv"

OUTPUT_DIR = BASE_DIR / "dataset/test/open_landmark_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

features = [
    "y12", "y8", "y11", "y7",
    "y16", "y6", "y15", "y10"
]

train_open = train[train.label == "POSE_OPEN"]
test_open = test[test.label == "POSE_OPEN"]

for feature in features:

    plt.figure(figsize=(7, 5))

    plt.boxplot(
        [
            train_open[feature],
            test_open[feature]
        ],
        tick_labels=["Training", "Test"]
    )

    plt.title(f"POSE_OPEN - {feature}")
    plt.ylabel("Normalized coordinate")
    plt.grid(axis="y", alpha=0.3)

    output_path = OUTPUT_DIR / f"{feature}.png"

    plt.savefig(output_path, dpi=150)
    plt.close()

    print("Saved:", output_path.name)

print("\nAll comparison plots generated!")