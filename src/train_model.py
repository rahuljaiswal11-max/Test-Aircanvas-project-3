
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "dataset" / "raw" / "hand_landmarks.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "signbridge_model.pkl"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_CLASSES = {
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
}

print("\nSIGNBRIDGE AI - THREE CLASS MODEL TRAINING")
print("------------------------------------------")


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded:", df.shape)

if "label" not in df.columns:
    raise ValueError("Label column missing!")

X = df.drop(columns=["label"])
y = df["label"]

if X.shape[1] != 63:
    raise ValueError("Expected exactly 63 features.")

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Dataset contains missing values.")

if not set(y.unique()).issubset(EXPECTED_CLASSES):
    raise ValueError("Unexpected gesture label found.")

if set(y.unique()) != EXPECTED_CLASSES:
    raise ValueError(
        "All three gesture classes must be present."
    )

if y.value_counts().min() < 2:
    raise ValueError(
        "Each class needs at least two samples."
    )


# ==========================================
# 3. CLASS DISTRIBUTION
# ==========================================

print("\nCLASS DISTRIBUTION")
print("------------------")

print(y.value_counts())

print("\nTotal samples:", len(df))


# ==========================================
# 4. TRAIN VALIDATION SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING INFORMATION")
print("--------------------")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_test))


# ==========================================
# 5. RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)


# ==========================================
# 6. MODEL TRAINING
# ==========================================

print("\nTraining three-class model...")

model.fit(
    X_train,
    y_train
)


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nMODEL EVALUATION")
print("----------------")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print(
    f"Macro F1 Score: "
    f"{macro_f1 * 100:.2f}%"
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        labels=sorted(EXPECTED_CLASSES),
        zero_division=0
    )
)

print("CONFUSION MATRIX")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(EXPECTED_CLASSES)
    )
)


# ==========================================
# 8. SAVE MODEL
# ==========================================

model_data = {
    "model": model,
    "feature_columns": X.columns.tolist(),
    "classes": model.classes_.tolist()
}

joblib.dump(
    model_data,
    MODEL_PATH
)

print("\nMODEL SAVED SUCCESSFULLY")

print("Model location:", MODEL_PATH)

print("\nRecognized classes:")

for gesture in model.classes_:
    print("-", gesture)

print("\nThree-class training completed!")
