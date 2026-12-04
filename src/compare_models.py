
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# File paths
OLD_MODEL_PATH = "backup/signbridge_model_before_day17.pkl"
NEW_MODEL_PATH = "models/signbridge_model.pkl"

TEST_PATH = "dataset/test/hand_landmarks_test_normalized.csv"

# Load models
old_data = joblib.load(OLD_MODEL_PATH)
new_data = joblib.load(NEW_MODEL_PATH)

old_model = old_data["model"]
new_model = new_data["model"]

features = old_data["feature_columns"]

# Load independent test data
df = pd.read_csv(TEST_PATH)

X_test = df[features]
y_test = df["label"]

models = {
    "OLD MODEL": old_model,
    "NEW MODEL": new_model
}

for name, model in models.items():

    predictions = model.predict(X_test)

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2)
    )

    print(
        "Balanced Accuracy:",
        round(balanced_accuracy_score(y_test, predictions) * 100, 2)
    )

    print(
        "Macro F1:",
        round(f1_score(y_test, predictions, average="macro") * 100, 2)
    )

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=old_data["classes"]
    ))
