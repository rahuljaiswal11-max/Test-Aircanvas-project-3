
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

print("\nDAY 37 - VISUAL LANDMARK COMPARISON")
print("=" * 60)

# 1. Load Day 30 dataset
data = pd.read_csv("dataset/raw/day30_new_samples.csv")

# 2. Load OLD baseline model
import joblib

bundle = joblib.load("models/signbridge_model.pkl")
model = bundle["model"]
features = bundle["feature_columns"]

# 3. Generate predictions
X = data[features]
data["predicted_label"] = model.predict(X)

# 4. Create groups
fist_correct = data[
    (data["label"] == "POSE_FIST") &
    (data["predicted_label"] == "POSE_FIST")
]

fist_wrong = data[
    (data["label"] == "POSE_FIST") &
    (data["predicted_label"] == "POSE_OPEN")
]

open_correct = data[
    (data["label"] == "POSE_OPEN") &
    (data["predicted_label"] == "POSE_OPEN")
]

open_wrong = data[
    (data["label"] == "POSE_OPEN") &
    (data["predicted_label"] == "POSE_FIST")
]

# 5. Output folder
output_dir = Path("dataset/test/day37_visualizations")
output_dir.mkdir(parents=True, exist_ok=True)


# 6. Boxplot comparison
def create_boxplot(group_a, group_b, selected_features,
                   title, filename):

    if len(group_a) == 0 or len(group_b) == 0:
        print("Not enough samples:", title)
        return

    values = []
    labels = []

    for feature in selected_features:
        values.append(group_a[feature].dropna().values)
        labels.append(feature + "\nWrong")

        values.append(group_b[feature].dropna().values)
        labels.append(feature + "\nCorrect")

    plt.figure(figsize=(13, 6))

    plt.boxplot(
        values,
        tick_labels=labels,
        showmeans=True
    )

    plt.title(title)
    plt.xlabel("Landmark features")
    plt.ylabel("Normalized coordinate value")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / filename, dpi=150)
    plt.close()

    print("Saved:", filename)


# 7. Mean comparison chart
def create_mean_chart(group_a, group_b, selected_features,
                      title, filename):

    if len(group_a) == 0 or len(group_b) == 0:
        print("Not enough samples:", title)
        return

    wrong_means = group_a[selected_features].mean()
    correct_means = group_b[selected_features].mean()

    x = np.arange(len(selected_features))
    width = 0.35

    plt.figure(figsize=(12, 6))

    plt.bar(
        x - width / 2,
        wrong_means.values,
        width,
        label="Wrong predictions"
    )

    plt.bar(
        x + width / 2,
        correct_means.values,
        width,
        label="Correct predictions"
    )

    plt.title(title)
    plt.xlabel("Landmark features")
    plt.ylabel("Mean normalized coordinate")
    plt.xticks(x, selected_features, rotation=45)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / filename, dpi=150)
    plt.close()

    print("Saved:", filename)


# 8. Selected features from Day 35
fist_features = [
    "x10", "x6", "x11", "x7",
    "x12", "x4", "x8"
]

open_features = [
    "z5", "x1", "z6", "x2",
    "z4", "z7"
]

# 9. Generate four graphs
create_boxplot(
    fist_wrong,
    fist_correct,
    fist_features,
    "FIST: Wrong vs Correct Predictions",
    "fist_boxplot.png"
)

create_mean_chart(
    fist_wrong,
    fist_correct,
    fist_features,
    "FIST: Mean Landmark Comparison",
    "fist_mean_comparison.png"
)

create_boxplot(
    open_wrong,
    open_correct,
    open_features,
    "OPEN: Wrong vs Correct Predictions",
    "open_boxplot.png"
)

create_mean_chart(
    open_wrong,
    open_correct,
    open_features,
    "OPEN: Mean Landmark Comparison",
    "open_mean_comparison.png"
)

print("\nGROUP SUMMARY")
print("-" * 60)
print("FIST correct:", len(fist_correct))
print("FIST wrong:", len(fist_wrong))
print("OPEN correct:", len(open_correct))
print("OPEN wrong:", len(open_wrong))

print("\nDAY 37 COMPLETED")
print("All graphs saved in:", output_dir)
