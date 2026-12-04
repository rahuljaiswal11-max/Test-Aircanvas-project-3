
import pandas as pd
import numpy as np

print("\nSIGNBRIDGE AI - OPEN vs FIST FEATURE ANALYSIS")
print("=" * 60)

# Load original training dataset
df = pd.read_csv(
    "dataset/raw/hand_landmarks.csv"
)

# Select only FIST and OPEN
df = df[
    df["label"].isin(["POSE_FIST", "POSE_OPEN"])
].copy()

print("\nCLASS DISTRIBUTION")
print(df["label"].value_counts())

# Extract feature columns
feature_columns = [
    col for col in df.columns
    if col != "label"
]

# Calculate class-wise feature means
fist = df[df["label"] == "POSE_FIST"]
open_hand = df[df["label"] == "POSE_OPEN"]

fist_mean = fist[feature_columns].mean()
open_mean = open_hand[feature_columns].mean()

# Calculate absolute mean differences
mean_difference = (
    open_mean - fist_mean
).abs()

# Calculate standardized difference (Cohen's d)
fist_std = fist[feature_columns].std()
open_std = open_hand[feature_columns].std()

pooled_std = np.sqrt(
    (fist_std ** 2 + open_std ** 2) / 2
)

effect_size = (
    (open_mean - fist_mean) /
    pooled_std.replace(0, np.nan)
).abs()

# Create analysis table
analysis = pd.DataFrame({
    "feature": feature_columns,
    "fist_mean": fist_mean.values,
    "open_mean": open_mean.values,
    "mean_difference": mean_difference.values,
    "effect_size": effect_size.values
})

analysis = analysis.sort_values(
    "effect_size",
    ascending=False
).reset_index(drop=True)

analysis.insert(
    0,
    "rank",
    range(1, len(analysis) + 1)
)

# Save results
analysis.to_csv(
    "dataset/test/open_fist_feature_analysis.csv",
    index=False
)

print("\nTOP 20 FEATURES BY STANDARDIZED DIFFERENCE")
print("-" * 55)

print(
    analysis.head(20).to_string(index=False)
)

# Top features by landmark
analysis["axis"] = analysis["feature"].str[0]
analysis["landmark"] = (
    analysis["feature"].str[1:].astype(int)
)

landmark_scores = (
    analysis.groupby("landmark")["effect_size"]
    .mean()
    .sort_values(ascending=False)
)

print("\nTOP 10 LANDMARKS")
print("-" * 40)
print(landmark_scores.head(10))

print("\nSaved:")
print("dataset/test/open_fist_feature_analysis.csv")

print("\nOPEN vs FIST ANALYSIS COMPLETED!")
