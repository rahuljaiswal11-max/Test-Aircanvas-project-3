
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

print("\nDAY 35 - FIST vs OPEN INVESTIGATION")
print("=" * 55)

# 1. Load dataset
data_path = Path("dataset/raw/day30_new_samples.csv")
data = pd.read_csv(data_path)

# 2. Load OLD baseline model
bundle = joblib.load("models/signbridge_model.pkl")

model = bundle["model"]
features = bundle["feature_columns"]

X = data[features]
y = data["label"]

# 3. Predict
predictions = model.predict(X)

data["predicted_label"] = predictions
data["correct"] = data["label"] == predictions

# 4. Select FIST and OPEN samples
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

print("\nGROUP COUNTS")
print("-" * 55)
print("FIST correctly predicted:", len(fist_correct))
print("FIST predicted as OPEN:", len(fist_wrong))
print("OPEN correctly predicted:", len(open_correct))
print("OPEN predicted as FIST:", len(open_wrong))

# 5. Compare feature distributions
def compare_groups(group_a, group_b, name):
    if len(group_a) < 2 or len(group_b) < 2:
        print("\nNot enough samples for:", name)
        return None

    mean_a = group_a[features].mean()
    mean_b = group_b[features].mean()

    std_a = group_a[features].std()
    std_b = group_b[features].std()

    pooled_std = np.sqrt(
        (std_a ** 2 + std_b ** 2) / 2
    )

    effect = (mean_a - mean_b).abs() / pooled_std.replace(0, np.nan)

    result = pd.DataFrame({
        "feature": features,
        "group_a_mean": mean_a.values,
        "group_b_mean": mean_b.values,
        "absolute_difference": (mean_a - mean_b).abs().values,
        "standardized_difference": effect.values
    })

    result = result.sort_values(
        "standardized_difference",
        ascending=False
    )

    print("\n", name)
    print("-" * 55)
    print(result.head(15).to_string(index=False))

    return result


# 6. Compare correctly and incorrectly classified FIST
fist_result = compare_groups(
    fist_wrong,
    fist_correct,
    "FIST WRONG vs FIST CORRECT"
)

# 7. Compare correctly and incorrectly classified OPEN
open_result = compare_groups(
    open_wrong,
    open_correct,
    "OPEN WRONG vs OPEN CORRECT"
)

# 8. Save reports
output_dir = Path("dataset/test")
output_dir.mkdir(parents=True, exist_ok=True)

if fist_result is not None:
    fist_result.to_csv(
        output_dir / "day35_fist_feature_analysis.csv",
        index=False
    )

if open_result is not None:
    open_result.to_csv(
        output_dir / "day35_open_feature_analysis.csv",
        index=False
    )

print("\nDAY 35 ANALYSIS COMPLETED")
print("Reports saved in dataset/test/")
