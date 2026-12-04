
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

print("\nDAY 50 - FINAL MODEL PERFORMANCE REVIEW")
print("=" * 75)

# Original independent test dataset
test_data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Advanced independent test features
advanced_test = pd.read_csv(
    "dataset/processed/advanced_test_features.csv"
)

y_true = test_data["label"]

# Verify test rows and labels match
assert len(test_data) == len(advanced_test), (
    "Test dataset row count mismatch!"
)

assert (
    test_data["label"].reset_index(drop=True)
    == advanced_test["label"].reset_index(drop=True)
).all(), "Test labels do not match!"

models = {
    "OLD_BASELINE": "models/signbridge_model.pkl",
    "ADVANCED_75": "models/signbridge_advanced_experiment.pkl",
    "SELECTED_20": "models/signbridge_selected_experiment.pkl",
    "DAY43_4_FEATURE": "models/signbridge_day43_experiment.pkl",
    "CALIBRATED_OLD": "models/signbridge_calibrated_experiment.pkl"
}

results = []

for name, path in models.items():

    print(f"\nEvaluating: {name}")

    bundle = joblib.load(path)

    model = bundle["model"]
    features = bundle["feature_columns"]

    # Use correct feature dataset
    if name == "ADVANCED_75":
        source_data = advanced_test
    else:
        source_data = test_data

    missing = [
        feature for feature in features
        if feature not in source_data.columns
    ]

    if missing:
        print("Missing features:", missing)
        raise ValueError(
            f"Feature mismatch in {name}"
        )

    X_test = source_data[features]

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_true, predictions
    )

    balanced = balanced_accuracy_score(
        y_true, predictions
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro"
    )

    results.append({
        "model": name,
        "features": len(features),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    })

final_results = pd.DataFrame(results)

final_results = final_results.sort_values(
    by="accuracy",
    ascending=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 75)

print(
    final_results.round(4).to_string(index=False)
)

output_path = (
    "dataset/test/day50_final_model_review.csv"
)

final_results.to_csv(
    output_path,
    index=False
)

print("\nSaved:", output_path)
print("\nDAY 50 COMPLETED")
