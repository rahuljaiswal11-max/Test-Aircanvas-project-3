
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    BASE_DIR / "dataset" / "raw"
    / "hand_landmarks.csv"
)

TEST_PATH = (
    BASE_DIR / "dataset" / "test"
    / "hand_landmarks_test_normalized.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "dataset" / "processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_OUTPUT = (
    OUTPUT_DIR / "advanced_train_features.csv"
)

TEST_OUTPUT = (
    OUTPUT_DIR / "advanced_test_features.csv"
)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nSIGNBRIDGE AI - ADVANCED FEATURE ENGINEERING")
print("=" * 55)

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)

# ==========================================
# 3. VALIDATE ORIGINAL FEATURES
# ==========================================

original_features = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

expected_columns = original_features + ["label"]

if list(train_df.columns) != expected_columns:
    raise ValueError(
        "Training dataset columns are incorrect!"
    )

if list(test_df.columns) != expected_columns:
    raise ValueError(
        "Testing dataset columns are incorrect!"
    )

if train_df.isnull().any().any():
    raise ValueError("Training dataset has missing values!")

if test_df.isnull().any().any():
    raise ValueError("Testing dataset has missing values!")

print("\nOriginal feature validation: PASSED")

# ==========================================
# 4. DEFINE FINGER LANDMARKS
# ==========================================

fingers = {
    "INDEX": (5, 6, 7, 8),
    "MIDDLE": (9, 10, 11, 12),
    "RING": (13, 14, 15, 16),
    "PINKY": (17, 18, 19, 20)
}

# ==========================================
# 5. GET 3D LANDMARK POINT
# ==========================================

def get_point(df, index):

    return df[
        [
            f"x{index}",
            f"y{index}",
            f"z{index}"
        ]
    ].to_numpy(dtype=float)


# ==========================================
# 6. CALCULATE JOINT ANGLE
# ==========================================

def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    dot = np.sum(
        ba * bc,
        axis=1
    )

    norm_ba = np.linalg.norm(
        ba,
        axis=1
    )

    norm_bc = np.linalg.norm(
        bc,
        axis=1
    )

    denominator = norm_ba * norm_bc

    cosine = np.divide(
        dot,
        denominator,
        out=np.full(len(dot), np.nan),
        where=denominator > 1e-10
    )

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return np.degrees(
        np.arccos(cosine)
    )


# ==========================================
# 7. CALCULATE FINGER DISTANCE
# ==========================================

def calculate_distance(df, base, tip):

    a = get_point(df, base)
    b = get_point(df, tip)

    return np.linalg.norm(
        b - a,
        axis=1
    )


# ==========================================
# 8. BUILD ADVANCED FEATURES
# ==========================================

def build_features(df):

    result = df[original_features].copy()

    for finger, (mcp, pip, dip, tip) in fingers.items():

        # PIP joint angle
        result[f"{finger}_PIP_ANGLE"] = (
            calculate_angle(
                get_point(df, mcp),
                get_point(df, pip),
                get_point(df, dip)
            )
        )

        # DIP joint angle
        result[f"{finger}_DIP_ANGLE"] = (
            calculate_angle(
                get_point(df, pip),
                get_point(df, dip),
                get_point(df, tip)
            )
        )

        # Base-to-tip 3D distance
        result[f"{finger}_DISTANCE"] = (
            calculate_distance(
                df,
                mcp,
                tip
            )
        )

    # Preserve original labels
    result["label"] = df["label"].values

    return result


# ==========================================
# 9. GENERATE TRAINING FEATURES
# ==========================================

print("\nBuilding training features...")

advanced_train = build_features(
    train_df
)

print(
    "Training advanced shape:",
    advanced_train.shape
)

# ==========================================
# 10. GENERATE TEST FEATURES
# ==========================================

print("\nBuilding independent test features...")

advanced_test = build_features(
    test_df
)

print(
    "Testing advanced shape:",
    advanced_test.shape
)

# ==========================================
# 11. VALIDATE FEATURE DATASETS
# ==========================================

train_feature_columns = [
    col for col in advanced_train.columns
    if col != "label"
]

test_feature_columns = [
    col for col in advanced_test.columns
    if col != "label"
]

if train_feature_columns != test_feature_columns:
    raise ValueError(
        "Advanced feature columns do not match!"
    )

if len(train_feature_columns) != 75:
    raise ValueError(
        "Expected exactly 75 features!"
    )

if not np.isfinite(
    advanced_train[train_feature_columns].to_numpy()
).all():
    raise ValueError(
        "Invalid values in training features!"
    )

if not np.isfinite(
    advanced_test[test_feature_columns].to_numpy()
).all():
    raise ValueError(
        "Invalid values in testing features!"
    )

print("\nFeature validation: PASSED")

# ==========================================
# 12. SAVE SEPARATE DATASETS
# ==========================================

advanced_train.to_csv(
    TRAIN_OUTPUT,
    index=False
)

advanced_test.to_csv(
    TEST_OUTPUT,
    index=False
)

# ==========================================
# 13. FINAL REPORT
# ==========================================

print("\n" + "=" * 55)
print("ADVANCED FEATURE ENGINEERING COMPLETED")
print("=" * 55)

print("\nTraining samples:", len(advanced_train))
print("Testing samples:", len(advanced_test))

print("Original features:", len(original_features))
print("Joint angle features:", 8)
print("Finger distance features:", 4)

print(
    "Total features:",
    len(train_feature_columns)
)

print("\nTraining class distribution:")
print(advanced_train["label"].value_counts())

print("\nTesting class distribution:")
print(advanced_test["label"].value_counts())

print("\nSaved files:")

print(TRAIN_OUTPUT)
print(TEST_OUTPUT)

print("\nOriginal datasets were not modified.")
print("Independent test dataset remains separate.")
