
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "dataset" / "raw" / "hand_landmarks.csv"
TEST_PATH = BASE_DIR / "dataset" / "test" / "hand_landmarks_test_normalized.csv"
MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

# Load model and datasets
saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
features = saved_data["feature_columns"]

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X_train = train[features]
y_train = train["label"]

X_test = test[features]
y_test = test["label"]

print("\nSIGNBRIDGE AI - TRAINING MODEL CHECK")
print("====================================")

# 1. Training predictions
train_predictions = model.predict(X_train)

print("\n1. TRAINING ACCURACY")
print(accuracy_score(y_train, train_predictions) * 100, "%")

print("\nTraining prediction counts:")
print(pd.Series(train_predictions).value_counts())

print("\nTraining confusion matrix:")
print(confusion_matrix(
    y_train,
    train_predictions,
    labels=model.classes_
))

# 2. Training classification report
print("\nTraining classification report:")
print(classification_report(
    y_train,
    train_predictions,
    labels=model.classes_,
    zero_division=0
))

# 3. Test prediction probabilities
test_probabilities = model.predict_proba(X_test)
test_predictions = model.predict(X_test)

print("\n2. TEST PREDICTION COUNTS")
print(pd.Series(test_predictions).value_counts())

print("\n3. AVERAGE CLASS PROBABILITIES BY ACTUAL LABEL")

for label in sorted(y_test.unique()):
    mask = y_test == label

    print("\nActual:", label)

    for index, class_name in enumerate(model.classes_):
        print(
            class_name,
            round(test_probabilities[mask, index].mean() * 100, 2),
            "%"
        )

# 4. Feature importance
print("\n4. TOP 15 IMPORTANT FEATURES")

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print(importance.head(15))

# 5. Class-wise feature differences
print("\n5. TOP 15 CLASS-SEPARATING FEATURES")

class_means = train.groupby("label")[features].mean()

difference = (
    class_means.loc["POSE_OPEN"] -
    class_means.loc["POSE_FIST"]
).abs().sort_values(ascending=False)

print(difference.head(15))

print("\nTraining model check completed.")
