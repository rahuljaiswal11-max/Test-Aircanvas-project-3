
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

TEST_PATH = (
    BASE_DIR
    / "dataset"
    / "test"
    / "hand_landmarks_test_normalized.csv"
)

RESULT_PATH = (
    BASE_DIR
    / "dataset"
    / "test"
    / "evaluation_results.csv"
)

ERROR_PATH = (
    BASE_DIR
    / "dataset"
    / "test"
    / "error_analysis.csv"
)


# ==========================================
# 2. CHECK FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_PATH}"
    )


# ==========================================
# 3. LOAD MODEL
# ==========================================

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

print("\nSignBridge AI Model Loaded Successfully!")


# ==========================================
# 4. LOAD TEST DATA
# ==========================================

test_df = pd.read_csv(TEST_PATH)

if "label" not in test_df.columns:
    raise ValueError("Missing label column.")

X_test = test_df[feature_columns]
y_test = test_df["label"]

if X_test.shape[1] != 63:
    raise ValueError("Expected 63 features.")

if X_test.isnull().any().any():
    raise ValueError("Missing feature values detected.")

if y_test.isnull().any():
    raise ValueError("Missing labels detected.")

print("\nIndependent Test Dataset Loaded!")
print("Dataset Shape:", test_df.shape)

print("\nClass Distribution:")
print(y_test.value_counts())


# ==========================================
# 5. MODEL PREDICTION
# ==========================================

y_pred = model.predict(X_test)

probabilities = model.predict_proba(X_test)

confidence = np.max(probabilities, axis=1) * 100


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("SIGNBRIDGE AI - INDEPENDENT EVALUATION")
print("=" * 55)

print(f"\nAccuracy:          {accuracy * 100:.2f}%")
print(f"Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Macro F1 Score:    {macro_f1 * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

labels = model.classes_

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

confusion_df = pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
)

print("\nConfusion Matrix:")
print(confusion_df)


# ==========================================
# 9. SAVE ALL PREDICTIONS
# ==========================================

results_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Confidence": np.round(confidence, 2)
})

results_df["Correct"] = (
    results_df["Actual"] == results_df["Predicted"]
)

results_df.to_csv(
    RESULT_PATH,
    index=False
)

print("\nPrediction results saved:")
print(RESULT_PATH)


# ==========================================
# 10. ERROR ANALYSIS
# ==========================================

errors_df = results_df[
    results_df["Correct"] == False
].copy()

errors_df.to_csv(
    ERROR_PATH,
    index=False
)

print("\n" + "=" * 55)
print("ERROR ANALYSIS")
print("=" * 55)

print("\nTotal Test Samples:", len(results_df))
print("Correct Predictions:", results_df["Correct"].sum())
print("Incorrect Predictions:", len(errors_df))

print(
    f"Error Rate: "
    f"{len(errors_df) / len(results_df) * 100:.2f}%"
)

if not errors_df.empty:

    print("\nActual vs Predicted Errors:")

    error_summary = pd.crosstab(
        errors_df["Actual"],
        errors_df["Predicted"]
    )

    print(error_summary)

    print("\nIncorrect Prediction Details:")

    print(
        errors_df.to_string(index=False)
    )

    print("\nLowest Confidence Errors:")

    print(
        errors_df.sort_values(
            "Confidence"
        ).head(10).to_string(index=False)
    )

else:

    print("\nNo incorrect predictions found!")


# ==========================================
# 11. SAVE ERROR ANALYSIS
# ==========================================

print("\nError analysis saved:")
print(ERROR_PATH)

print("\nIndependent Evaluation Completed!")
