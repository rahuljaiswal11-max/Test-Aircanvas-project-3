
import numpy as np
import pandas as pd
from pathlib import Path

print("\nDAY 38 - FEATURE DISCRIMINATION ANALYSIS")
print("=" * 65)

# 1. Load Day 30 dataset
data = pd.read_csv("dataset/raw/day30_new_samples.csv")

# 2. Load model feature names
import joblib

bundle = joblib.load("models/signbridge_model.pkl")
features = bundle["feature_columns"]

# 3. Select actual FIST and OPEN samples
fist = data[data["label"] == "POSE_FIST"][features]
open_hand = data[data["label"] == "POSE_OPEN"][features]

print("\nDATA SUMMARY")
print("-" * 65)
print("FIST samples:", len(fist))
print("OPEN samples:", len(open_hand))
print("Features:", len(features))


# 4. Calculate feature statistics
results = []

for feature in features:

    fist_values = fist[feature].dropna().values
    open_values = open_hand[feature].dropna().values

    if len(fist_values) < 2 or len(open_values) < 2:
        continue

    fist_mean = np.mean(fist_values)
    open_mean = np.mean(open_values)

    fist_std = np.std(fist_values, ddof=1)
    open_std = np.std(open_values, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(
        (
            (len(fist_values) - 1) * fist_std ** 2
            +
            (len(open_values) - 1) * open_std ** 2
        )
        /
        (len(fist_values) + len(open_values) - 2)
    )

    if pooled_std > 0:
        cohens_d = abs(fist_mean - open_mean) / pooled_std
    else:
        cohens_d = 0

    # Histogram-based distribution overlap
    combined = np.concatenate([fist_values, open_values])

    edges = np.histogram_bin_edges(
        combined,
        bins="fd"
    )

    if len(edges) < 2:
        edges = np.linspace(
            combined.min() - 0.001,
            combined.max() + 0.001,
            11
        )

    fist_hist, _ = np.histogram(
        fist_values,
        bins=edges,
        density=False
    )

    open_hist, _ = np.histogram(
        open_values,
        bins=edges,
        density=False
    )

    fist_prob = fist_hist / len(fist_values)
    open_prob = open_hist / len(open_values)

    overlap = np.minimum(
        fist_prob,
        open_prob
    ).sum()

    results.append({
        "feature": feature,
        "fist_mean": fist_mean,
        "open_mean": open_mean,
        "fist_std": fist_std,
        "open_std": open_std,
        "mean_difference": abs(fist_mean - open_mean),
        "cohens_d": cohens_d,
        "histogram_overlap": overlap
    })


# 5. Create report
report = pd.DataFrame(results)

report = report.sort_values(
    "cohens_d",
    ascending=False
).reset_index(drop=True)

report.insert(
    0,
    "rank",
    range(1, len(report) + 1)
)

# 6. Display top 20
print("\nTOP 20 DISCRIMINATIVE FEATURES")
print("-" * 65)

print(
    report.head(20).round(4).to_string(index=False)
)

# 7. Display most overlapping features
print("\nTOP 10 FEATURES WITH HIGHEST OVERLAP")
print("-" * 65)

overlap_report = report.sort_values(
    "histogram_overlap",
    ascending=False
)

print(
    overlap_report.head(10).round(4).to_string(index=False)
)

# 8. Save report
output = Path(
    "dataset/test/day38_feature_discrimination.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(output, index=False)

print("\nREPORT SAVED:", output)
print("\nDAY 38 ANALYSIS COMPLETED")
