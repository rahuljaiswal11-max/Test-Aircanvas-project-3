
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("\nSIGNBRIDGE AI - OLD BASELINE RECHECK")
print("=" * 50)

# Load original backup model
backup = joblib.load(
    "backup/signbridge_model_before_day17.pkl"
)

model = backup["model"]
features = backup["feature_columns"]
classes = backup["classes"]

# Load original normalized independent test data
test = pd.read_csv(
    "dataset/test/hand_landmarks_test_normalized.csv"
)

# Verify feature columns
missing = [col for col in features if col not in test.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

X_test = test[features]
y_test = test["label"]

if len(test) != 160:
    raise ValueError("Expected 160 independent test samples.")

# Fresh predictions
predictions = model.predict(X_test)

# Metrics
print("\nINDEPENDENT TEST RESULTS")
print("-" * 40)

print("Samples:", len(test))
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
print(
    "Balanced Accuracy:",
    f"{balanced_accuracy_score(y_test, predictions) * 100:.2f}%"
)
print(
    "Macro F1:",
    f"{f1_score(y_test, predictions, average='macro') * 100:.2f}%"
)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    labels=classes,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("Class order:", classes)
print(confusion_matrix(
    y_test,
    predictions,
    labels=classes
))

# Save fresh results separately
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

results["Correct"] = (
    results["Actual"] == results["Predicted"]
)

results.to_csv(
    "dataset/test/old_backup_recheck.csv",
    index=False
)

print("\nFresh results saved:")
print("dataset/test/old_backup_recheck.csv")

print("\nOLD BASELINE RECHECK COMPLETED!")
