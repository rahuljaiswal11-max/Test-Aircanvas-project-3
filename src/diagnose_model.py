
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "dataset" / "raw" / "hand_landmarks.csv"
TEST_PATH = BASE_DIR / "dataset" / "test" / "hand_landmarks_test.csv"
MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

print("\nSIGNBRIDGE AI - COMPLETE DIAGNOSIS")
print("===================================")

# 1. Load files
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
features = saved_data["feature_columns"]

# 2. Dataset information
print("\n1. DATASET INFORMATION")

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nTraining labels:")
print(train_df["label"].value_counts())

print("\nTesting labels:")
print(test_df["label"].value_counts())

# 3. Validate columns and values
print("\n2. DATA VALIDATION")

print("Training missing values:", train_df.isnull().sum().sum())
print("Testing missing values:", test_df.isnull().sum().sum())

print("Training duplicate rows:", train_df.duplicated().sum())
print("Testing duplicate rows:", test_df.duplicated().sum())

print("Feature count:", len(features))

# 4. Model predictions
X_test = test_df[features]
y_test = test_df["label"]

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

print("\n3. MODEL PREDICTIONS")

print("Prediction counts:")
print(pd.Series(predictions).value_counts())

print("\nConfusion matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
))

print("Independent accuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

# 5. Prediction confidence by actual class
print("\n4. PREDICTION CONFIDENCE")

for index, class_name in enumerate(model.classes_):
    print(
        class_name,
        "average probability:",
        round(probabilities[:, index].mean() * 100, 2), "%"
    )

# 6. Compare feature distributions
print("\n5. FEATURE DISTRIBUTION COMPARISON")

for label in sorted(train_df["label"].unique()):

    train_part = train_df[
        train_df["label"] == label
    ][features]

    test_part = test_df[
        test_df["label"] == label
    ][features]

    print("\nCLASS:", label)

    train_mean = train_part.mean()
    test_mean = test_part.mean()

    difference = (train_mean - test_mean).abs()

    print("Training average:", round(train_mean.mean(), 5))
    print("Testing average:", round(test_mean.mean(), 5))
    print("Average feature difference:",
          round(difference.mean(), 5))

    print("\nTop 10 different features:")
    print(difference.sort_values(
        ascending=False
    ).head(10).round(5))

# 7. Check coordinate ranges
print("\n6. COORDINATE RANGE CHECK")

for name, data in [
    ("TRAINING", train_df),
    ("TESTING", test_df)
]:
    print("\n", name)

    for coordinate in ["x", "y", "z"]:
        columns = [
            col for col in features
            if col.endswith(f"_{coordinate}")
        ]

        values = data[columns].to_numpy()

        print(
            coordinate,
            "min:", round(values.min(), 4),
            "max:", round(values.max(), 4),
            "mean:", round(values.mean(), 4)
        )

# 8. Inspect individual test samples
print("\n7. SAMPLE PREDICTIONS")

for i in range(min(10, len(test_df))):
    print(
        f"Sample {i + 1}:",
        "Actual =", y_test.iloc[i],
        "| Predicted =", predictions[i],
        "| Probabilities =", np.round(probabilities[i], 3)
    )

print("\nCOMPLETE DIAGNOSIS FINISHED")
