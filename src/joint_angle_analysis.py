
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASETS
# ==========================================

TRAIN_PATH = "dataset/raw/hand_landmarks.csv"
TEST_PATH = "dataset/test/hand_landmarks_test_normalized.csv"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nSIGNBRIDGE AI - JOINT ANGLE ANALYSIS")
print("=" * 50)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# ==========================================
# 2. DEFINE FINGER JOINTS
# ==========================================

fingers = {
    "INDEX": (5, 6, 7, 8),
    "MIDDLE": (9, 10, 11, 12),
    "RING": (13, 14, 15, 16),
    "PINKY": (17, 18, 19, 20)
}


# ==========================================
# 3. CALCULATE 3D JOINT ANGLE
# ==========================================

def get_point(df, index):

    return df[
        [f"x{index}", f"y{index}", f"z{index}"]
    ].to_numpy(dtype=float)


def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    dot_product = np.sum(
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
        dot_product,
        denominator,
        out=np.full_like(dot_product, np.nan),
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
# 4. EXTRACT JOINT ANGLES
# ==========================================

def extract_joint_angles(df):

    result = pd.DataFrame(index=df.index)

    for finger, (mcp, pip, dip, tip) in fingers.items():

        # PIP angle
        result[f"{finger}_PIP"] = calculate_angle(
            get_point(df, mcp),
            get_point(df, pip),
            get_point(df, dip)
        )

        # DIP angle
        result[f"{finger}_DIP"] = calculate_angle(
            get_point(df, pip),
            get_point(df, dip),
            get_point(df, tip)
        )

    result["label"] = df["label"]

    return result


# ==========================================
# 5. ANALYZE TRAINING DATA
# ==========================================

train_angles = extract_joint_angles(
    train_df
)

test_angles = extract_joint_angles(
    test_df
)

classes = [
    "POSE_OPEN",
    "POSE_FIST"
]

train_angles = train_angles[
    train_angles["label"].isin(classes)
]

test_angles = test_angles[
    test_angles["label"].isin(classes)
]

angle_features = [
    col for col in train_angles.columns
    if col != "label"
]


# ==========================================
# 6. PRINT TRAINING MEANS
# ==========================================

print("\n" + "=" * 50)
print("TRAINING JOINT ANGLE MEANS")
print("=" * 50)

print(
    train_angles.groupby("label")[
        angle_features
    ].mean().round(2).to_string()
)


# ==========================================
# 7. PRINT TEST MEANS
# ==========================================

print("\n" + "=" * 50)
print("INDEPENDENT TEST JOINT ANGLE MEANS")
print("=" * 50)

print(
    test_angles.groupby("label")[
        angle_features
    ].mean().round(2).to_string()
)


# ==========================================
# 8. STANDARD DEVIATION
# ==========================================

print("\n" + "=" * 50)
print("TRAINING ANGLE STANDARD DEVIATION")
print("=" * 50)

print(
    train_angles.groupby("label")[
        angle_features
    ].std().round(2).to_string()
)

print("\n" + "=" * 50)
print("TEST ANGLE STANDARD DEVIATION")
print("=" * 50)

print(
    test_angles.groupby("label")[
        angle_features
    ].std().round(2).to_string()
)


# ==========================================
# 9. SAVE RESULTS
# ==========================================

train_angles.to_csv(
    "dataset/test/training_joint_angles_analysis.csv",
    index=False
)

test_angles.to_csv(
    "dataset/test/testing_joint_angles_analysis.csv",
    index=False
)

print("\nAnalysis files saved successfully!")

print("\nJOINT ANGLE ANALYSIS COMPLETED!")
