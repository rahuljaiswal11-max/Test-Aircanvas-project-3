
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    BASE_DIR / "dataset" / "raw" / "hand_landmarks.csv"
)

TEST_PATH = (
    BASE_DIR / "dataset" / "test"
    / "hand_landmarks_test_normalized.csv"
)

# =====================================
# 2. CHECK FILES
# =====================================

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training file missing: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Test file missing: {TEST_PATH}")

# =====================================
# 3. LOAD DATASETS
# =====================================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("\n=====================================")
print("       SIGNBRIDGE AI DATASET AUDIT")
print("=====================================")

# =====================================
# 4. DATASET INFORMATION
# =====================================

print("\nTRAINING DATASET")
print("----------------")
print("Shape:", train.shape)
print("Total samples:", len(train))
print("\nClass distribution:")
print(train["label"].value_counts())

print("\nTEST DATASET")
print("------------")
print("Shape:", test.shape)
print("Total samples:", len(test))
print("\nClass distribution:")
print(test["label"].value_counts())

# =====================================
# 5. FEATURE VALIDATION
# =====================================

if "label" not in train.columns or "label" not in test.columns:
    raise ValueError("Both datasets must contain a label column.")

train_features = [
    col for col in train.columns if col != "label"
]

test_features = [
    col for col in test.columns if col != "label"
]

if train_features != test_features:
    raise ValueError(
        "Training and test feature columns do not match!"
    )

if len(train_features) != 63:
    raise ValueError(
        f"Expected 63 features, found {len(train_features)}"
    )

features = train_features

print("\nFEATURE VALIDATION")
print("------------------")
print("Feature count:", len(features))
print("Feature columns match: YES")

# =====================================
# 6. MISSING VALUES
# =====================================

print("\nMISSING VALUES")
print("--------------")
print("Training:", train.isnull().sum().sum())
print("Testing:", test.isnull().sum().sum())

# =====================================
# 7. CLASS-WISE FEATURE COMPARISON
# =====================================

print("\nCLASS-WISE FEATURE VARIATION")
print("=============================")

for label in sorted(train["label"].unique()):

    train_data = train[
        train["label"] == label
    ][features]

    test_data = test[
        test["label"] == label
    ][features]

    print(f"\n{label}")

    print("Training samples:", len(train_data))
    print("Testing samples:", len(test_data))

    train_std = train_data.std().mean()
    test_std = test_data.std().mean()

    print(
        "Training mean feature std:",
        round(train_std, 5)
    )

    print(
        "Testing mean feature std:",
        round(test_std, 5)
    )

    if train_std > 0:
        ratio = test_std / train_std
        print("Test/Train variation ratio:", round(ratio, 3))
    else:
        print("Variation ratio: Cannot calculate")

# =====================================
# 8. LABEL VALIDATION
# =====================================

print("\nLABEL VALIDATION")
print("----------------")

print("Training labels:", sorted(train["label"].unique()))
print("Test labels:", sorted(test["label"].unique()))

# =====================================
# 9. FINAL SUMMARY
# =====================================

print("\n=====================================")
print("           AUDIT COMPLETED")
print("=====================================")

print("Training samples:", len(train))
print("Independent test samples:", len(test))
print("Features per sample:", len(features))

print("\nDo not add independent test samples")
print("to the training dataset.")

print("\nSignBridge AI Dataset Audit Finished!")
