
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\nDAY 45 - INDEPENDENT TEST EVALUATION")
print("=" * 65)

# Load independent original test data
data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Load original training feature names
old_bundle = joblib.load(
    "models/signbridge_model.pkl"
)

# Load Day43 experimental model
new_bundle = joblib.load(
    "models/signbridge_day43_experiment.pkl"
)

old_model = old_bundle["model"]
old_features = old_bundle["feature_columns"]

new_model = new_bundle["model"]
new_features = new_bundle["feature_columns"]

X_old = data[old_features]
X_new = data[new_features]

y_true = data["label"]

# Predict using both models
old_predictions = old_model.predict(X_old)
new_predictions = new_model.predict(X_new)


def evaluate(name, predictions):

    print(f"\n{name}")
    print("-" * 65)

    accuracy = accuracy_score(y_true, predictions)

    balanced = balanced_accuracy_score(
        y_true, predictions
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro"
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            predictions,
            labels=[
                "POSE_FIST",
                "POSE_OPEN",
                "POSE_THUMBS_UP"
            ]
        )
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    }


old_result = evaluate(
    "OLD BASELINE - 63 FEATURES",
    old_predictions
)

new_result = evaluate(
    "DAY 43 EXPERIMENT - 4 FEATURES",
    new_predictions
)

# Save comparison
comparison = pd.DataFrame([
    old_result,
    new_result
])

comparison.to_csv(
    "dataset/test/day45_independent_comparison.csv",
    index=False
)

print("\nFINAL COMPARISON")
print("=" * 65)
print(comparison.to_string(index=False))

print(
    "\nSaved: dataset/test/day45_independent_comparison.csv"
)

print("\nDAY 45 COMPLETED")
