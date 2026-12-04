
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

print("\nDAY 39 - FEATURE STABILITY ANALYSIS")
print("=" * 65)

# Load datasets
train = pd.read_csv("dataset/raw/hand_landmarks.csv")
day30 = pd.read_csv("dataset/raw/day30_new_samples.csv")

# Load model feature names
bundle = joblib.load("models/signbridge_model.pkl")
features = bundle["feature_columns"]

# Select FIST and OPEN
def get_effect_sizes(data, dataset_name):

    fist = data[data["label"] == "POSE_FIST"][features]
    open_hand = data[data["label"] == "POSE_OPEN"][features]

    results = []

    for feature in features:

        a = fist[feature].dropna().values
        b = open_hand[feature].dropna().values

        if len(a) < 2 or len(b) < 2:
            continue

        std_a = np.std(a, ddof=1)
        std_b = np.std(b, ddof=1)

        pooled = np.sqrt(
            (
                (len(a) - 1) * std_a**2
                + (len(b) - 1) * std_b**2
            ) / (len(a) + len(b) - 2)
        )

        if pooled == 0:
            effect = 0
        else:
            effect = abs(np.mean(a) - np.mean(b)) / pooled

        results.append({
            "feature": feature,
            f"{dataset_name}_effect": effect
        })

    return pd.DataFrame(results)


# Calculate effect sizes independently
original = get_effect_sizes(train, "original")
new_data = get_effect_sizes(day30, "day30")

# Merge rankings
comparison = original.merge(
    new_data,
    on="feature"
)

comparison["original_rank"] = (
    comparison["original_effect"]
    .rank(ascending=False, method="min")
)

comparison["day30_rank"] = (
    comparison["day30_effect"]
    .rank(ascending=False, method="min")
)

comparison["rank_difference"] = (
    comparison["original_rank"]
    - comparison["day30_rank"]
).abs()

comparison = comparison.sort_values(
    "day30_effect",
    ascending=False
)

# Top feature comparison
top_original = set(
    original.nlargest(10, "original_effect")["feature"]
)

top_day30 = set(
    new_data.nlargest(10, "day30_effect")["feature"]
)

common = top_original.intersection(top_day30)

print("\nDATASET SIZES")
print("-" * 65)
print("Original FIST:", sum(train["label"] == "POSE_FIST"))
print("Original OPEN:", sum(train["label"] == "POSE_OPEN"))
print("Day30 FIST:", sum(day30["label"] == "POSE_FIST"))
print("Day30 OPEN:", sum(day30["label"] == "POSE_OPEN"))

print("\nTOP 10 ORIGINAL TRAINING FEATURES")
print("-" * 65)
print(
    original.nlargest(10, "original_effect")
    .round(4)
    .to_string(index=False)
)

print("\nTOP 10 DAY30 FEATURES")
print("-" * 65)
print(
    new_data.nlargest(10, "day30_effect")
    .round(4)
    .to_string(index=False)
)

print("\nTOP 10 COMMON FEATURES")
print("-" * 65)
print(sorted(common))
print("Common feature count:", len(common), "/ 10")

# Save full report
output = Path(
    "dataset/test/day39_feature_stability.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

comparison.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 39 COMPLETED")
