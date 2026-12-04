
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

print("\nDAY 47 - PREDICTION CONFIDENCE ANALYSIS")
print("=" * 65)

# Load independent test data
data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Load both model bundles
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

y_true = data["label"]

# Calculate predictions and confidence
def get_predictions(model, features, name):

    X = data[features]

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    confidence = np.max(probabilities, axis=1)

    result = pd.DataFrame({
        "actual": y_true,
        "predicted": predictions,
        "confidence": confidence
    })

    result["correct"] = (
        result["actual"] == result["predicted"]
    )

    result["model"] = name

    return result


old_result = get_predictions(
    old_model,
    old_features,
    "OLD"
)

new_result = get_predictions(
    new_model,
    new_features,
    "NEW"
)

combined = pd.concat(
    [old_result, new_result],
    ignore_index=True
)

# Overall confidence
print("\nOVERALL CONFIDENCE")
print("-" * 65)

print(
    combined.groupby(
        ["model", "correct"]
    )["confidence"]
    .agg(["count", "mean", "min", "max"])
    .round(4)
    .to_string()
)

# Class-wise confidence
print("\nCLASS-WISE CONFIDENCE")
print("-" * 65)

print(
    combined.groupby(
        ["model", "actual", "correct"]
    )["confidence"]
    .agg(["count", "mean"])
    .round(4)
    .to_string()
)

# High-confidence wrong predictions
print("\nHIGH-CONFIDENCE WRONG PREDICTIONS")
print("-" * 65)

wrong = combined[
    (combined["correct"] == False) &
    (combined["confidence"] >= 0.70)
]

print(
    wrong.sort_values(
        "confidence",
        ascending=False
    ).head(20).round(4).to_string(index=False)
)

# Save report
output = Path(
    "dataset/test/day47_confidence_analysis.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

combined.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 47 COMPLETED")
