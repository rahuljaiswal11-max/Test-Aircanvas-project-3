
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "advanced_train_features.csv"
)

MODEL_PATH = (
    BASE_DIR / "models"
    / "signbridge_advanced_experiment.pkl"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\nSIGNBRIDGE AI - ADVANCED MODEL TRAINING")
print("=" * 50)

print("Dataset shape:", df.shape)

# ==========================================
# 3. PREPARE FEATURES
# ==========================================

feature_columns = [
    col for col in df.columns
    if col != "label"
]

X = df[feature_columns]
y = df["label"]

print("\nClass distribution:")
print(y.value_counts())

print("\nTotal features:", len(feature_columns))

if len(feature_columns) != 75:
    raise ValueError("Expected 75 features!")

# ==========================================
# 4. TRAIN VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

# ==========================================
# 5. RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\nTraining advanced model...")

model.fit(
    X_train,
    y_train
)

# ==========================================
# 6. VALIDATION
# ==========================================

predictions = model.predict(X_val)

accuracy = accuracy_score(
    y_val,
    predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    predictions
)

macro_f1 = f1_score(
    y_val,
    predictions,
    average="macro"
)

print("\nMODEL EVALUATION")
print("-" * 40)

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Balanced Accuracy:", round(balanced_accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1 * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        predictions
    )
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        y_val,
        predictions,
        labels=model.classes_
    )
)

# ==========================================
# 7. SAVE EXPERIMENTAL MODEL
# ==========================================

model_data = {
    "model": model,
    "feature_columns": feature_columns,
    "classes": model.classes_.tolist()
}

joblib.dump(
    model_data,
    MODEL_PATH
)

print("\nADVANCED MODEL SAVED!")
print(MODEL_PATH)

print("\nActive OLD MODEL was not modified.")
print("Independent test data was not used for training.")
print("\nADVANCED MODEL TRAINING COMPLETED!")
