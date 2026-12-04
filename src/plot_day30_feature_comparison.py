
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

train = pd.read_csv("dataset/raw/hand_landmarks.csv")
new = pd.read_csv("dataset/raw/day30_new_samples.csv")

output_dir = Path("dataset/test/day30_feature_plots")
output_dir.mkdir(parents=True, exist_ok=True)

selected = {
    "POSE_OPEN": ["y6", "y10", "y5", "y9", "y7"],
    "POSE_FIST": ["x9", "z2", "z3", "z1", "x5"],
    "POSE_THUMBS_UP": ["y1", "z5", "z6", "z7", "z8"]
}

for label, features in selected.items():

    old = train[train.label == label]
    fresh = new[new.label == label]

    for feature in features:

        plt.figure(figsize=(7, 5))

        plt.boxplot(
            [
                old[feature].dropna(),
                fresh[feature].dropna()
            ],
            tick_labels=["Original Training", "Day 30 New"]
        )

        plt.title(f"{label} - {feature}")
        plt.ylabel("Normalized coordinate")
        plt.grid(axis="y", alpha=0.3)

        filename = f"{label}_{feature}.png"

        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()

print("15 comparison plots generated.")
print("Location:", output_dir)
