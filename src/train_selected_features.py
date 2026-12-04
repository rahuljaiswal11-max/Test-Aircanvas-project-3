
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

print("\nSIGNBRIDGE AI - FEATURE SELECTION EXPERIMENT")
print("=" * 60)

# Load original training data
df = pd.read_csv("dataset/raw/hand_landmarks.csv")

X = df.drop(columns=["label"])
y = df["label"]

# Split FIRST, before feature selection
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_val))

# Select FIST and OPEN from training split only
fist_mask = y_train == "POSE_FIST"
open_mask = y_train == "POSE_OPEN"

fist_data = X_train.loc[fist_mask]
open_data = X_train.loc[open_mask]

# Calculate standardized differences using training split only
fist_mean = fist_data.mean()
open_mean = open_data.mean()

fist_std = fist_data.std()
open_std = open_data.std()

pooled_std = np.sqrt(
    (fist_std ** 2 + open_std ** 2) / 2
)

effect_size = (
    (open_mean - fist_mean).abs() /
    pooled_std.replace(0, np.nan)
).fillna(0)

# Select top 20 features
selected_features = (
    effect_size
    .sort_values(ascending=False)
    .head(20)
    .index
    .tolist()
)

print("\nSELECTED TOP 20 FEATURES")
for rank, feature in enumerate(selected_features, 1):
    print(f"{rank}. {feature}")

# Baseline model: all 63 features
baseline = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_val)

# Selected feature model: 20 features
selected_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

selected_model.fit(
    X_train[selected_features],
    y_train
)

selected_predictions = selected_model.predict(
    X_val[selected_features]
)

# Evaluation helper
def show_results(name, actual, predicted):
    print(f"\n{name}")
    print("-" * 45)

    print(
        f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%"
    )

    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy_score(actual, predicted) * 100:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{f1_score(actual, predicted, average='macro') * 100:.2f}%"
    )

    print(
        classification_report(
            actual,
            predicted,
            zero_division=0
        )
    )

show_results(
    "BASELINE - 63 FEATURES",
    y_val,
    baseline_predictions
)

show_results(
    "SELECTED MODEL - 20 FEATURES",
    y_val,
    selected_predictions
)

# Save experiment model separately
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": selected_model,
        "feature_columns": selected_features,
        "classes": selected_model.classes_.tolist()
    },
    "models/signbridge_selected_experiment.pkl"
)

print("\nExperimental model saved:")
print("models/signbridge_selected_experiment.pkl")

print("\nActive OLD model was not modified.")
print("Independent test dataset was not used.")

print("\nFEATURE SELECTION EXPERIMENT COMPLETED!")
