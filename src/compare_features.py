
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASETS
# ==========================================

TRAIN_PATH = "dataset/raw/hand_landmarks.csv"

TEST_PATH = (
    "dataset/test/"
    "hand_landmarks_test_normalized.csv"
)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nSIGNBRIDGE AI - FEATURE ANALYSIS")
print("=" * 45)

print("\nTraining shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# ==========================================
# 2. SELECT OPEN AND FIST
# ==========================================

classes = ["POSE_OPEN", "POSE_FIST"]

train = train_df[
    train_df["label"].isin(classes)
].copy()

test = test_df[
    test_df["label"].isin(classes)
].copy()

features = [
    col for col in train.columns
    if col != "label"
]

# Ensure feature columns match
if features != [
    col for col in test.columns if col != "label"
]:
    raise ValueError("Feature columns do not match!")

print("\nOPEN and FIST samples:")
print("\nTraining:")
print(train["label"].value_counts())

print("\nTesting:")
print(test["label"].value_counts())


# ==========================================
# 3. FEATURE MEAN COMPARISON
# ==========================================

train_means = train.groupby("label")[features].mean()
test_means = test.groupby("label")[features].mean()

print("\n" + "=" * 45)
print("TRAINING FEATURE MEANS")
print("=" * 45)

for gesture in classes:
    print(f"\n{gesture}")
    print(train_means.loc[gesture].round(4).to_string())


# ==========================================
# 4. FEATURE VARIATION
# ==========================================

train_stds = train.groupby("label")[features].std()
test_stds = test.groupby("label")[features].std()

print("\n" + "=" * 45)
print("MEAN FEATURE STANDARD DEVIATION")
print("=" * 45)

for gesture in classes:

    print(f"\n{gesture}")

    print(
        "Training:",
        round(train_stds.loc[gesture].mean(), 5)
    )

    print(
        "Testing:",
        round(test_stds.loc[gesture].mean(), 5)
    )


# ==========================================
# 5. MOST DIFFERENT FEATURES
# ==========================================

difference = (
    train_means.loc["POSE_OPEN"]
    - train_means.loc["POSE_FIST"]
).abs()

top_features = difference.sort_values(
    ascending=False
).head(15)

print("\n" + "=" * 45)
print("TOP 15 DIFFERENT FEATURES")
print("=" * 45)

print(top_features.round(5).to_string())


# ==========================================
# 6. FINGER LANDMARK SUMMARY
# ==========================================

print("\n" + "=" * 45)
print("FINGER LANDMARK FEATURE GUIDE")
print("=" * 45)

finger_points = {
    "THUMB": [1, 2, 3, 4],
    "INDEX": [5, 6, 7, 8],
    "MIDDLE": [9, 10, 11, 12],
    "RING": [13, 14, 15, 16],
    "PINKY": [17, 18, 19, 20]
}

for finger, points in finger_points.items():

    cols = [
        f"{axis}{point}"
        for point in points
        for axis in ["x", "y", "z"]
    ]

    print(f"\n{finger}")

    for gesture in classes:

        value = train_means.loc[
            gesture, cols
        ].mean()

        print(
            f"{gesture}: {value:.5f}"
        )


# ==========================================
# 7. SAVE SUMMARY
# ==========================================

summary = pd.DataFrame({
    "OPEN_MEAN": train_means.loc["POSE_OPEN"],
    "FIST_MEAN": train_means.loc["POSE_FIST"],
    "ABS_DIFFERENCE": difference
})

summary.to_csv(
    "dataset/test/open_fist_feature_analysis.csv"
)

print("\nAnalysis saved successfully!")
print(
    "dataset/test/open_fist_feature_analysis.csv"
)

print("\nFEATURE ANALYSIS COMPLETED!")
