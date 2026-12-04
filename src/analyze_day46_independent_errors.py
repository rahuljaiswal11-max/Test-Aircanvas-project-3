
import joblib
import pandas as pd
from pathlib import Path

print("\nDAY 46 - INDEPENDENT TEST ERROR ANALYSIS")
print("=" * 65)

# Load independent test data
data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Load both models
old_bundle = joblib.load(
    "models/signbridge_model.pkl"
)

new_bundle = joblib.load(
    "models/signbridge_day43_experiment.pkl"
)

old_model = old_bundle["model"]
new_model = new_bundle["model"]

old_features = old_bundle["feature_columns"]
new_features = new_bundle["feature_columns"]

# Generate predictions
y_true = data["label"]

old_predictions = old_model.predict(
    data[old_features]
)

new_predictions = new_model.predict(
    data[new_features]
)

# Create comparison
result = pd.DataFrame({
    "actual": y_true,
    "old_prediction": old_predictions,
    "new_prediction": new_predictions
})

result["old_correct"] = (
    result["actual"] == result["old_prediction"]
)

result["new_correct"] = (
    result["actual"] == result["new_prediction"]
)

result["error_category"] = "Both Correct"

result.loc[
    (~result["old_correct"]) &
    (~result["new_correct"]),
    "error_category"
] = "Both Wrong"

result.loc[
    result["old_correct"] &
    (~result["new_correct"]),
    "error_category"
] = "OLD Only Correct"

result.loc[
    (~result["old_correct"]) &
    result["new_correct"],
    "error_category"
] = "New Only Correct"


# Overall comparison
print("\nOVERALL ERROR COMPARISON")
print("-" * 65)

print(
    result["error_category"]
    .value_counts()
    .to_string()
)

# Class-wise comparison
print("\nCLASS-WISE ERROR COMPARISON")
print("-" * 65)

for label in [
    "POSE_FIST",
    "POSE_OPEN",
    "POSE_THUMBS_UP"
]:

    subset = result[result["actual"] == label]

    print(f"\n{label}")
    print("Total:", len(subset))
    print("OLD correct:", subset["old_correct"].sum())
    print("NEW correct:", subset["new_correct"].sum())

    print(
        subset["error_category"]
        .value_counts()
        .to_string()
    )


# Confusion comparison
print("\nFIST PREDICTION COMPARISON")
print("-" * 65)

fist = result[result["actual"] == "POSE_FIST"]

print(
    pd.crosstab(
        fist["old_prediction"],
        fist["new_prediction"]
    )
)


# Save reports
output_dir = Path("dataset/test")
output_dir.mkdir(parents=True, exist_ok=True)

result.to_csv(
    output_dir / "day46_error_comparison.csv",
    index=False
)

wrong = result[
    result["error_category"] != "Both Correct"
]

wrong.to_csv(
    output_dir / "day46_wrong_samples.csv",
    index=False
)

print("\nSaved:")
print("dataset/test/day46_error_comparison.csv")
print("dataset/test/day46_wrong_samples.csv")

print("\nDAY 46 COMPLETED")
