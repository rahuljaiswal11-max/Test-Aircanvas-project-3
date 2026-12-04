
import pandas as pd
import numpy as np

TRAIN_PATH = "dataset/raw/hand_landmarks.csv"
TEST_PATH = "dataset/test/hand_landmarks_test_normalized.csv"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

fingers = {
    "INDEX": (5, 8),
    "MIDDLE": (9, 12),
    "RING": (13, 16),
    "PINKY": (17, 20)
}

def calculate_distance(df, base, tip):

    dx = df[f"x{tip}"] - df[f"x{base}"]
    dy = df[f"y{tip}"] - df[f"y{base}"]
    dz = df[f"z{tip}"] - df[f"z{base}"]

    return np.sqrt(dx**2 + dy**2 + dz**2)


def analyze(df, dataset_name):

    print("\n" + "=" * 50)
    print(dataset_name)
    print("=" * 50)

    selected = df[
        df["label"].isin(["POSE_OPEN", "POSE_FIST"])
    ].copy()

    for finger, (base, tip) in fingers.items():

        selected[finger] = calculate_distance(
            selected, base, tip
        )

    print("\nMean finger extension distance:")

    result = selected.groupby("label")[
        list(fingers.keys())
    ].mean()

    print(result.round(4).to_string())

    print("\nStandard deviation:")

    variation = selected.groupby("label")[
        list(fingers.keys())
    ].std()

    print(variation.round(4).to_string())


analyze(train, "TRAINING DATA")
analyze(test, "INDEPENDENT TEST DATA")

print("\nFINGER EXTENSION ANALYSIS COMPLETED!")
