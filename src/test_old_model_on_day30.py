
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

MODEL_PATH = "models/signbridge_model.pkl"
DATA_PATH = "dataset/raw/day30_new_samples.csv"

# Load model bundle
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_cols = bundle["feature_columns"]

# Load new dataset
df = pd.read_csv(DATA_PATH)

X = df[feature_cols]
y_true = df["label"]

# Predict
y_pred = model.predict(X)

labels = [
    "POSE_FIST",
    "POSE_OPEN",
    "POSE_THUMBS_UP"
]

print("\nOLD BASELINE - DAY 30 EVALUATION")
print("=" * 45)

print("Total samples:", len(df))

print(
    "Accuracy:",
    round(accuracy_score(y_true, y_pred) * 100, 2),
    "%"
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(y_true, y_pred) * 100,
        2
    ),
    "%"
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print(labels)

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )
)

# Save predictions separately
df["predicted_label"] = y_pred
df["correct"] = df["label"] == df["predicted_label"]

output_path = "dataset/test/day30_old_model_predictions.csv"

df.to_csv(output_path, index=False)

print("\nPredictions saved:", output_path)
print("\nOriginal model and datasets were not modified.")
