
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\nSIGNBRIDGE AI - SELECTED MODEL EVALUATION")
print("=" * 55)

# Load experimental model
saved = joblib.load(
    "models/signbridge_selected_experiment.pkl"
)

model = saved["model"]
features = saved["feature_columns"]
classes = saved["classes"]

# Load original independent test data
test = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

X_test = test[features]
y_test = test["label"]

# Predict
predictions = model.predict(X_test)

print("\nINDEPENDENT TEST RESULTS")
print("-" * 40)

print(
    f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%"
)

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy_score(y_test, predictions) * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{f1_score(y_test, predictions, average='macro') * 100:.2f}%"
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        labels=classes,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("Class order:", classes)

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )
)

# Save predictions
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

results["Correct"] = (
    results["Actual"] == results["Predicted"]
)

results.to_csv(
    "dataset/test/selected_evaluation_results.csv",
    index=False
)

print("\nResults saved:")
print("dataset/test/selected_evaluation_results.csv")

print("\nActive OLD model was not modified.")
print("Independent test data was not used for training.")
print("\nSELECTED MODEL EVALUATION COMPLETED!")
