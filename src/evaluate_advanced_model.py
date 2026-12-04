
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\nSIGNBRIDGE AI - INDEPENDENT TEST EVALUATION")
print("=" * 55)

# Load advanced model
advanced_data = joblib.load(
    "models/signbridge_advanced_experiment.pkl"
)

advanced_model = advanced_data["model"]
feature_columns = advanced_data["feature_columns"]

# Load independent test dataset
test_df = pd.read_csv(
    "dataset/processed/advanced_test_features.csv"
)

X_test = test_df[feature_columns]
y_test = test_df["label"]

print("\nIndependent test samples:", len(test_df))
print("Total features:", len(feature_columns))

# Predict
predictions = advanced_model.predict(X_test)

# Evaluation metrics
accuracy = accuracy_score(y_test, predictions)
balanced = balanced_accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nADVANCED MODEL RESULTS")
print("-" * 40)

print(f"Accuracy:           {accuracy * 100:.2f}%")
print(f"Balanced Accuracy:  {balanced * 100:.2f}%")
print(f"Macro F1:           {macro_f1 * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("-" * 40)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("-" * 40)

classes = advanced_data["classes"]

print("Class order:", classes)

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )
)

# Save individual predictions
results = pd.DataFrame({
    "actual": y_test,
    "predicted": predictions
})

results["correct"] = (
    results["actual"] == results["predicted"]
)

results.to_csv(
    "dataset/test/advanced_evaluation_results.csv",
    index=False
)

print("\nResults saved:")
print("dataset/test/advanced_evaluation_results.csv")

print("\nINDEPENDENT TEST EVALUATION COMPLETED!")
