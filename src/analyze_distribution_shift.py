
import pandas as pd
import numpy as np
from pathlib import Path

print("\nSIGNBRIDGE AI - DATA DISTRIBUTION ANALYSIS")
print("=" * 60)

# Load normalized datasets
train = pd.read_csv(
    "dataset/raw/hand_landmarks.csv"
)

test = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Feature columns
features = [
    col for col in train.columns
    if col != "label"
]

# Verify matching columns
missing = [col for col in features if col not in test.columns]

if missing:
    raise ValueError(f"Missing test features: {missing}")

if len(features) != 63:
    raise ValueError(f"Expected 63 features, found {len(features)}")

print("\nDATASET INFORMATION")
print("-" * 45)

print("Training shape:", train.shape)
print("Testing shape:", test.shape)
print("Features:", len(features))

print("\nTRAINING CLASS DISTRIBUTION")
print(train["label"].value_counts())

print("\nTEST CLASS DISTRIBUTION")
print(test["label"].value_counts())

# Compare each class separately
all_results = []

for label in sorted(train["label"].unique()):

    train_class = train[train["label"] == label][features]
    test_class = test[test["label"] == label][features]

    if len(test_class) == 0:
        print(f"\nSkipping {label}: no test samples")
        continue

    train_mean = train_class.mean()
    test_mean = test_class.mean()

    train_std = train_class.std()
    test_std = test_class.std()

    # Standardized mean difference
    pooled_std = np.sqrt(
        (train_std ** 2 + test_std ** 2) / 2
    )

    effect = (
        (test_mean - train_mean).abs() /
        pooled_std.replace(0, np.nan)
    )

    # Standard deviation ratio
    std_ratio = (
        test_std /
        train_std.replace(0, np.nan)
    )

    result = pd.DataFrame({
        "label": label,
        "feature": features,
        "train_mean": train_mean.values,
        "test_mean": test_mean.values,
        "train_std": train_std.values,
        "test_std": test_std.values,
        "mean_difference": (
            test_mean - train_mean
        ).abs().values,
        "standardized_difference": effect.values,
        "std_ratio": std_ratio.values
    })

    all_results.append(result)

    result = result.sort_values(
        "standardized_difference",
        ascending=False
    )

    print(f"\n{label} - TOP 10 DISTRIBUTION SHIFTS")
    print("-" * 55)

    print(
        result[
            [
                "feature",
                "train_mean",
                "test_mean",
                "standardized_difference",
                "std_ratio"
            ]
        ].head(10).to_string(index=False)
    )

# Save all results
output_dir = Path("dataset/test")
output_dir.mkdir(parents=True, exist_ok=True)

if not all_results:
    raise ValueError("No matching classes found.")

final = pd.concat(all_results, ignore_index=True)

final.to_csv(
    output_dir / "distribution_shift_analysis.csv",
    index=False
)

# Overall summary by class
print("\nCLASS-WISE SHIFT SUMMARY")
print("-" * 50)

summary = (
    final.groupby("label")
    .agg(
        average_shift=("standardized_difference", "mean"),
        maximum_shift=("standardized_difference", "max"),
        features_analyzed=("feature", "count")
    )
)

print(summary.to_string())

print("\nSaved:")
print("dataset/test/distribution_shift_analysis.csv")

print("\nDISTRIBUTION ANALYSIS COMPLETED!")
print("Original datasets were not modified.")
