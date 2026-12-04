
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

print("\nDAY 48 - CONFIDENCE CALIBRATION")
print("=" * 65)

# Load independent test dataset
data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

y_true = data["label"].to_numpy()

# Load models
old_bundle = joblib.load(
    "models/signbridge_model.pkl"
)

new_bundle = joblib.load(
    "models/signbridge_day43_experiment.pkl"
)

models = {
    "OLD": (
        old_bundle["model"],
        old_bundle["feature_columns"]
    ),
    "NEW": (
        new_bundle["model"],
        new_bundle["feature_columns"]
    )
}

all_results = []

for name, (model, features) in models.items():

    probabilities = model.predict_proba(
        data[features]
    )

    predictions = model.predict(
        data[features]
    )

    confidence = probabilities.max(axis=1)
    correct = (predictions == y_true).astype(int)

    result = pd.DataFrame({
        "model": name,
        "actual": y_true,
        "predicted": predictions,
        "confidence": confidence,
        "correct": correct
    })

    result["confidence_bin"] = pd.cut(
        result["confidence"],
        bins=[0, 0.5, 0.6, 0.7, 0.8, 1.000001],
        labels=[
            "0.0-0.5",
            "0.5-0.6",
            "0.6-0.7",
            "0.7-0.8",
            "0.8-1.0"
        ],
        include_lowest=True
    )

    print(f"\n{name} MODEL CALIBRATION")
    print("-" * 65)

    calibration = result.groupby(
        "confidence_bin",
        observed=False
    ).agg(
        samples=("correct", "count"),
        average_confidence=("confidence", "mean"),
        actual_accuracy=("correct", "mean")
    )

    print(calibration.round(4).to_string())

    # Multiclass Brier score
    classes = model.classes_.tolist()

    one_hot = np.column_stack([
        (y_true == cls).astype(int)
        for cls in classes
    ])

    brier = np.mean(
        np.sum((probabilities - one_hot) ** 2, axis=1)
    )

    print(f"\nMulticlass Brier score: {brier:.4f}")

    all_results.append(result)


# Save detailed confidence bins
combined = pd.concat(
    all_results,
    ignore_index=True
)

output = Path(
    "dataset/test/day48_calibration_analysis.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

combined.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 48 COMPLETED")
