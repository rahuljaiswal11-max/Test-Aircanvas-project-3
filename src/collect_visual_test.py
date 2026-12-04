
import cv2
import mediapipe as mp
import pandas as pd
from pathlib import Path
from datetime import datetime

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
VISUAL_DIR = BASE_DIR / "dataset" / "visual_test"
IMAGE_DIR = VISUAL_DIR / "images"
CSV_PATH = VISUAL_DIR / "visual_test_landmarks.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# Landmark columns: 21 points x 3 coordinates
FEATURE_COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

COLUMNS = FEATURE_COLUMNS + [
    "sample_id",
    "label",
    "image_path"
]

LABEL_MAP = {
    "1": "POSE_OPEN",
    "2": "POSE_FIST",
    "3": "POSE_THUMBS_UP"
}


def main():
    print("\nSIGNBRIDGE AI - VISUAL TEST COLLECTION")
    print("--------------------------------------")
    print("1. POSE_OPEN")
    print("2. POSE_FIST")
    print("3. POSE_THUMBS_UP")

    choice = input("\nSelect gesture (1/2/3): ").strip()

    if choice not in LABEL_MAP:
        print("Invalid choice. Please run again.")
        return

    label = LABEL_MAP[choice]
    print(f"\nSelected gesture: {label}")
    print("Press S to save a sample.")
    print("Press Q to quit.")

    if CSV_PATH.exists():
        existing_df = pd.read_csv(CSV_PATH)
        next_id = len(existing_df) + 1
    else:
        existing_df = pd.DataFrame(columns=COLUMNS)
        next_id = 1

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera could not be opened.")
        return

    saved_count = 0

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:
                success, frame = cap.read()

                if not success:
                    print("Camera frame not received.")
                    break

                frame = cv2.flip(frame, 1)
                clean_frame = frame.copy()

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                hand_detected = False
                landmarks = None

                if results.multi_hand_landmarks:
                    hand_detected = True
                    landmarks = results.multi_hand_landmarks[0]

                    mp_draw.draw_landmarks(
                        frame,
                        landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                cv2.putText(
                    frame,
                    f"Gesture: {label}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Saved: {saved_count} | S: Save | Q: Quit",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                cv2.imshow("SignBridge AI - Visual Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("s"):
                    if not hand_detected or landmarks is None:
                        print("No hand detected. Try again.")
                        continue

                    sample_id = next_id
                    filename = f"sample_{sample_id:04d}.jpg"
                    image_path = IMAGE_DIR / filename

                    saved = cv2.imwrite(
                        str(image_path),
                        clean_frame
                    )

                    if not saved:
                        print("Image could not be saved.")
                        continue

                    row = {}

                    for i, point in enumerate(landmarks.landmark):
                        row[f"x{i}"] = point.x
                        row[f"y{i}"] = point.y
                        row[f"z{i}"] = point.z

                    row["sample_id"] = sample_id
                    row["label"] = label
                    row["image_path"] = str(
                        image_path.relative_to(BASE_DIR)
                    )

                    new_row = pd.DataFrame([row], columns=COLUMNS)

                    new_row.to_csv(
                        CSV_PATH,
                        mode="a",
                        header=not CSV_PATH.exists(),
                        index=False
                    )

                    next_id += 1
                    saved_count += 1

                    print(
                        f"Saved sample {sample_id}: {label}"
                    )

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nCollection finished. Samples saved: {saved_count}")
    print(f"CSV location: {CSV_PATH}")


if __name__ == "__main__":
    main()
