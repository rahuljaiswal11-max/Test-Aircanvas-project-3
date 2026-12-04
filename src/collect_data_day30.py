
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "day30_new_samples.csv"
)

DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

VALID_LABELS = [
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
]

COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
] + ["label"]

# Heuristic duplicate threshold.
# Lower value = more samples accepted.
# Higher value = more similar samples rejected.
DUPLICATE_THRESHOLD = 0.015


# ==========================================
# 2. SELECT GESTURE
# ==========================================

print("\nSIGNBRIDGE AI - DAY 30 DATA COLLECTION")
print("--------------------------------------")

print("1. POSE_OPEN")
print("2. POSE_FIST")
print("3. POSE_THUMBS_UP")

label_map = {
    "1": "POSE_OPEN",
    "2": "POSE_FIST",
    "3": "POSE_THUMBS_UP"
}

choice = input("\nSelect gesture (1/2/3): ").strip()

if choice not in label_map:
    raise ValueError("Invalid choice!")

label = label_map[choice]

target_count = input(
    "How many NEW samples do you want? "
).strip()

if not target_count.isdigit() or int(target_count) < 1:
    raise ValueError("Enter a valid positive number.")

target_count = int(target_count)


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def extract_features(hand_landmarks):

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks.landmark
        ],
        dtype=np.float64
    )

    # Wrist-relative normalization
    points = points - points[0]

    # Scale normalization
    scale = np.max(
        np.linalg.norm(points, axis=1)
    )

    if not np.isfinite(scale) or scale <= 0:
        return None

    points = points / scale

    features = points.flatten()

    if len(features) != 63:
        return None

    if not np.isfinite(features).all():
        return None

    return features


# ==========================================
# 4. LOAD DAY 30 DATA ONLY
# ==========================================

if DATA_PATH.exists() and DATA_PATH.stat().st_size > 0:

    df = pd.read_csv(DATA_PATH)

    if list(df.columns) != COLUMNS:
        raise ValueError("Unexpected CSV columns.")

    if not set(df["label"].dropna()).issubset(
        set(VALID_LABELS)
    ):
        raise ValueError("Unexpected gesture labels.")

else:

    df = pd.DataFrame(columns=COLUMNS)


# Keep existing samples of this gesture
# for duplicate comparison.

accepted_features = []

same_class = df[df["label"] == label]

for _, row in same_class.iterrows():

    values = row.drop(labels=["label"]).to_numpy(
        dtype=np.float64
    )

    if len(values) == 63 and np.isfinite(values).all():
        accepted_features.append(values)


# ==========================================
# 5. MEDIAPIPE INITIALIZATION
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# ==========================================
# 6. CAMERA INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    hands.close()

    raise RuntimeError("Camera not available!")

saved_count = 0
rejected_count = 0

print("\nSelected:", label)
print("Target:", target_count)
print("Duplicate threshold:", DUPLICATE_THRESHOLD)

print("\nCollection instructions:")
print("- Change hand distance")
print("- Change wrist angle")
print("- Change hand position")
print("- Keep the selected gesture correct")
print("- Press SPACE to save")
print("- Press Q to quit")

# ==========================================
# 7. COLLECTION LOOP
# ==========================================

try:

    while saved_count < target_count:

        success, frame = cap.read()

        if not success:
            print("Camera frame unavailable.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        current_features = None

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            current_features = extract_features(hand)

            status = "HAND DETECTED"
            color = (0, 255, 0)

        else:

            status = "SHOW YOUR HAND"
            color = (0, 0, 255)

        cv2.putText(
            frame,
            f"Gesture: {label}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Saved: {saved_count}/{target_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Rejected: {rejected_count}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            "SPACE: SAVE | Q: QUIT",
            (20, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "SignBridge AI - Day 30 Collector",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == 32:

            if current_features is None:

                print("No valid hand detected.")
                continue

            # Compare with existing samples
            # of the same gesture only.

            if accepted_features:

                differences = [
                    np.mean(
                        np.abs(current_features - old)
                    )
                    for old in accepted_features
                ]

                nearest_difference = min(differences)

                if nearest_difference < DUPLICATE_THRESHOLD:

                    rejected_count += 1

                    print(
                        "REJECTED: Too similar to an existing sample.",
                        "Difference:",
                        round(nearest_difference, 5)
                    )

                    continue

            row = current_features.tolist() + [label]

            new_data = pd.DataFrame(
                [row],
                columns=COLUMNS
            )

            new_data.to_csv(
                DATA_PATH,
                mode="a",
                header=(
                    not DATA_PATH.exists()
                    or DATA_PATH.stat().st_size == 0
                ),
                index=False
            )

            accepted_features.append(current_features.copy())

            saved_count += 1

            print(
                f"Saved {saved_count}/{target_count}: {label}"
            )

        if key == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


# ==========================================
# 8. COLLECTION SUMMARY
# ==========================================

print("\n--------------------------------------")
print("DAY 30 COLLECTION COMPLETED")
print("--------------------------------------")

print("Gesture:", label)
print("New samples saved:", saved_count)
print("Rejected similar samples:", rejected_count)

if DATA_PATH.exists():

    final_df = pd.read_csv(DATA_PATH)

    print("\nDay 30 dataset distribution:")
    print(final_df["label"].value_counts())

    print("\nTotal Day 30 samples:", len(final_df))

print("\nSaved separately at:")
print(DATA_PATH)

print("\nOriginal training dataset was not modified.")
