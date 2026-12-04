
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

print("\nDAY 44 - MODEL COMPARISON")
print("=" * 60)

# Load data
data = pd.read_csv(
    "dataset/raw/day30_new_samples.csv"
)

y = data["label"]

# Load models
old_bundle = joblib.load(
    "models/signbridge_model.pkl"
)

new_bundle = joblib.load(
    "models/signbridge_day43_experiment.pkl"
)

old_model = old_bundle["model"]
old_features = old_bundle["feature_columns"]

new_model = new_bundle["model"]
new_features = new_bundle["feature_columns"]

# Same validation split as Day 43
_, X_val, _, y_val = train_test_split(
    data[old_features],
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# OLD model predictions
old_predictions = old_model.predict(X_val)

# NEW model predictions
new_predictions = new_model.predict(
    X_val[new_features]
)

# Evaluation function
def evaluate(name, predictions):

    accuracy = accuracy_score(
        y_val, predictions
    )

    balanced = balanced_accuracy_score(
        y_val, predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print(f"\n{name}")
    print("-" * 60)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0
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
    "dataset/test/day44_model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

print("\nSaved: dataset/test/day44_model_comparison.csv")
print("\nDAY 44 COMPLETED")
