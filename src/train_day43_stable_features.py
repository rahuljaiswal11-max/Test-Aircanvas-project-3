
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)
from sklearn.model_selection import train_test_split

print("\nDAY 43 - STABLE FEATURE EXPERIMENT")
print("=" * 60)

# Load Day30 data
data = pd.read_csv("dataset/raw/day30_new_samples.csv")

# Load feature frequency report
report = pd.read_csv(
    "dataset/test/day42_top_feature_frequency.csv"
)

# Select non-constant features appearing in top 10
selected = report[
    (report["top10_frequency_percent"] >= 90) &
    (~report["feature"].isin(["x0", "y0", "z0"]))
]["feature"].tolist()

print("\nSELECTED FEATURES")
print(selected)
print("Total:", len(selected))

# Prepare data
X = data[selected]
y = data["label"]

# Stratified split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train experimental model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)
balanced = balanced_accuracy_score(y_val, predictions)
macro_f1 = f1_score(
    y_val,
    predictions,
    average="macro"
)

print("\nVALIDATION RESULTS")
print("-" * 60)
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

# Save experimental bundle
bundle = {
    "model": model,
    "feature_columns": selected,
    "classes": model.classes_.tolist()
}

output = Path(
    "models/signbridge_day43_experiment.pkl"
)

joblib.dump(bundle, output)

print("\nExperimental model saved:", output)
print("\nDAY 43 COMPLETED")
