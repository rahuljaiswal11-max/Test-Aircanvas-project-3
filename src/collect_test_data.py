
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

VISUAL_DIR = BASE_DIR / "dataset" / "visual_test"
IMAGE_DIR = VISUAL_DIR / "images"

CSV_PATH = VISUAL_DIR / "visual_test_landmarks.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

COLUMNS += ["sample_id", "label", "image_path"]

LABEL_MAP = {
    "1": "POSE_OPEN",
    "2": "POSE_FIST",
    "3": "POSE_THUMBS_UP"
}


# ==========================================
# 2. SELECT GESTURE
# ==========================================

print("\nSIGNBRIDGE AI - VISUAL TEST COLLECTION")
print("---------------------------------------")

print("1. POSE_OPEN")
print("2. POSE_FIST")
print("3. POSE_THUMBS_UP")

choice = input("\nSelect gesture (1/2/3): ").strip()

if choice not in LABEL_MAP:
    raise ValueError("Invalid gesture selection.")

label = LABEL_MAP[choice]

count_input = input("Number of samples: ").strip()

if not count_input.isdigit() or int(count_input) < 1:
    raise ValueError("Enter a valid positive number.")

target_count = int(count_input)


# ==========================================
# 3. CHECK EXISTING VISUAL DATA
# ==========================================

if CSV_PATH.exists() and CSV_PATH.stat().st_size > 0:

    existing_df = pd.read_csv(CSV_PATH)

    if list(existing_df.columns) != COLUMNS:
        raise ValueError("Visual dataset columns do not match.")

    if not existing_df.empty:
        next_id = len(existing_df) + 1
    else:
        next_id = 1

else:

    existing_df = pd.DataFrame(columns=COLUMNS)
    next_id = 1


# ==========================================
# 4. MEDIAPIPE INITIALIZATION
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
# 5. CAMERA INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    hands.close()

    raise RuntimeError("Camera not available!")

saved_count = 0

print("\nGesture:", label)
print("Target:", target_count)
print("SPACE = Save | Q = Quit")


# ==========================================
# 6. COLLECTION LOOP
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

            current_features = []

            for lm in hand.landmark:

                current_features.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

        status = (
            "HAND DETECTED"
            if current_features is not None
            else "SHOW YOUR HAND"
        )

        cv2.putText(
            frame,
            f"Gesture: {label}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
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
            status,
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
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
            "SignBridge AI - Visual Test",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == 32:

            if current_features is None:
                print("No hand detected. Not saved.")
                continue

            sample_id = f"VIS_{next_id:04d}"

            image_name = f"{sample_id}_{label}.jpg"

            image_path = IMAGE_DIR / image_name

            # Save camera image
            image_saved = cv2.imwrite(
                str(image_path),
                frame
            )

            if not image_saved:
                print("Image save failed.")
                continue

            row = (
                current_features
                + [
                    sample_id,
                    label,
                    str(image_path.relative_to(BASE_DIR))
                ]
            )

            new_row = pd.DataFrame(
                [row],
                columns=COLUMNS
            )

            new_row.to_csv(
                CSV_PATH,
                mode="a",
                header=not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0,
                index=False
            )

            saved_count += 1
            next_id += 1

            print(
                f"Saved {saved_count}/{target_count}: "
                f"{sample_id} - {label}"
            )

        elif key == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


# ==========================================
# 7. COLLECTION SUMMARY
# ==========================================

print("\n---------------------------------------")
print("VISUAL COLLECTION COMPLETED")
print("---------------------------------------")

print("Gesture:", label)
print("New samples:", saved_count)
print("Image folder:", IMAGE_DIR)
print("CSV file:", CSV_PATH)

if CSV_PATH.exists():

    final_df = pd.read_csv(CSV_PATH)

    print("\nVisual dataset distribution:")
    print(final_df["label"].value_counts())

    print("\nTotal visual samples:", len(final_df))
