
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. LOAD INDEPENDENT TEST DATASET
# ==========================================

PATH = "dataset/test/hand_landmarks_test_normalized.csv"

df = pd.read_csv(PATH)

print("\nSIGNBRIDGE AI - FINGER FEATURE VISUALIZATION")
print("=" * 50)

print("Dataset loaded:", df.shape)


# ==========================================
# 2. DEFINE FINGER LANDMARKS
# ==========================================

fingers = {
    "INDEX": (5, 8),
    "MIDDLE": (9, 12),
    "RING": (13, 16),
    "PINKY": (17, 20)
}


# ==========================================
# 3. CALCULATE 3D FINGER EXTENSION
# ==========================================

for finger, (base, tip) in fingers.items():

    dx = df[f"x{tip}"] - df[f"x{base}"]
    dy = df[f"y{tip}"] - df[f"y{base}"]
    dz = df[f"z{tip}"] - df[f"z{base}"]

    df[finger] = np.sqrt(
        dx**2 + dy**2 + dz**2
    )


# ==========================================
# 4. VALIDATE GESTURE LABELS
# ==========================================

required_labels = [
    "POSE_OPEN",
    "POSE_FIST"
]

for label in required_labels:

    if label not in df["label"].values:
        raise ValueError(
            f"Missing gesture: {label}"
        )


# ==========================================
# 5. OPEN GESTURE BOXPLOT
# ==========================================

open_data = [
    df.loc[
        df["label"] == "POSE_OPEN",
        finger
    ].dropna()

    for finger in fingers
]

plt.figure(figsize=(10, 6))

plt.boxplot(
    open_data,
    tick_labels=list(fingers.keys()),
    patch_artist=True,
    showmeans=True
)

plt.title(
    "OPEN Finger Extension - Independent Test"
)

plt.xlabel("Finger")
plt.ylabel("Normalized 3D Distance")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "dataset/test/open_finger_boxplot.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. FIST GESTURE BOXPLOT
# ==========================================

fist_data = [
    df.loc[
        df["label"] == "POSE_FIST",
        finger
    ].dropna()

    for finger in fingers
]

plt.figure(figsize=(10, 6))

plt.boxplot(
    fist_data,
    tick_labels=list(fingers.keys()),
    patch_artist=True,
    showmeans=True
)

plt.title(
    "FIST Finger Extension - Independent Test"
)

plt.xlabel("Finger")
plt.ylabel("Normalized 3D Distance")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "dataset/test/fist_finger_boxplot.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. DISPLAY SUMMARY
# ==========================================

print("\nCharts saved successfully!")

print(
    "\nOPEN:",
    "dataset/test/open_finger_boxplot.png"
)

print(
    "FIST:",
    "dataset/test/fist_finger_boxplot.png"
)

print("\nFINGER VISUALIZATION COMPLETED!")
