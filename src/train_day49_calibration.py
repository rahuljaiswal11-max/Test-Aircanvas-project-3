
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss

print("\nDAY 49 - SIGMOID CALIBRATION EXPERIMENT")
print("=" * 65)

# Load training data
train_data = pd.read_csv(
    "dataset/raw/hand_landmarks.csv"
)

# Load independent test data
test_data = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Load OLD production model bundle
bundle = joblib.load(
    "models/signbridge_model.pkl"
)

old_model = bundle["model"]
features = bundle["feature_columns"]

X_train = train_data[features]
y_train = train_data["label"]

X_test = test_data[features]
y_test = test_data["label"]

classes = old_model.classes_

# Fit sigmoid calibration using training data only
calibrated_model = CalibratedClassifierCV(
    estimator=old_model,
    method="sigmoid",
    cv=5,
    ensemble=True
)

print("\nTraining calibrated model...")
calibrated_model.fit(X_train, y_train)

def calculate_metrics(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    one_hot = np.column_stack([
        (y.to_numpy() == cls).astype(int)
        for cls in model.classes_
    ])

    brier = np.mean(
        np.sum((probabilities - one_hot) ** 2, axis=1)
    )

    accuracy = accuracy_score(y, predictions)

    loss = log_loss(
        y,
        probabilities,
        labels=model.classes_
    )

    return accuracy, brier, loss


# Evaluate OLD model
old_accuracy, old_brier, old_loss = calculate_metrics(
    old_model, X_test, y_test
)

# Evaluate calibrated model
cal_accuracy, cal_brier, cal_loss = calculate_metrics(
    calibrated_model, X_test, y_test
)

print("\nINDEPENDENT TEST COMPARISON")
print("-" * 65)

results = pd.DataFrame([
    {
        "model": "OLD",
        "accuracy": old_accuracy,
        "brier_score": old_brier,
        "log_loss": old_loss
    },
    {
        "model": "CALIBRATED_OLD",
        "accuracy": cal_accuracy,
        "brier_score": cal_brier,
        "log_loss": cal_loss
    }
])

print(results.round(4).to_string(index=False))

# Save experimental calibrated model
model_path = Path(
    "models/signbridge_calibrated_experiment.pkl"
)

joblib.dump(
    {
        "model": calibrated_model,
        "feature_columns": features,
        "classes": list(classes)
    },
    model_path
)

# Save comparison report
report_path = Path(
    "dataset/test/day49_calibration_comparison.csv"
)

report_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    report_path,
    index=False
)

print("\nSaved model:", model_path)
print("Saved report:", report_path)

print("\nDAY 49 COMPLETED")
