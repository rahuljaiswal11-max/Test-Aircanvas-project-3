
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

print("\nSIGNBRIDGE AI - DISTRIBUTION VISUALIZATION")
print("=" * 55)

train = pd.read_csv(
    "dataset/raw/hand_landmarks.csv"
)

test = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

output_dir = Path("dataset/test/distribution_plots")
output_dir.mkdir(parents=True, exist_ok=True)

# Selected features based on Day 28 results
features = [
    "y12",
    "y11",
    "y16",
    "y8",
    "y7",
    "y15"
]

classes = [
    "POSE_FIST",
    "POSE_OPEN"
]

for label in classes:

    for feature in features:

        train_values = train.loc[
            train["label"] == label,
            feature
        ].dropna()

        test_values = test.loc[
            test["label"] == label,
            feature
        ].dropna()

        plt.figure(figsize=(7, 5))

        plt.boxplot(
            [train_values, test_values],
            tick_labels=["Training", "Independent Test"]
        )

        plt.title(f"{label} - {feature}")
        plt.ylabel("Normalized Feature Value")
        plt.grid(axis="y", alpha=0.3)

        filename = (
            f"{label}_{feature}_boxplot.png"
        )

        plt.tight_layout()

        plt.savefig(
            output_dir / filename,
            dpi=150
        )

        plt.close()

        print("Saved:", filename)

print("\nAll distribution plots generated!")
