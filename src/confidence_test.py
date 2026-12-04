
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def extract_features(hand):

    points = [
        [lm.x, lm.y, lm.z]
        for lm in hand.landmark
    ]

    wrist = points[0]

    relative = [
        [
            p[0] - wrist[0],
            p[1] - wrist[1],
            p[2] - wrist[2]
        ]
        for p in points
    ]

    scale = max(
        np.linalg.norm(p)
        for p in relative
    )

    if scale == 0:
        return None

    return [
        coordinate / scale
        for point in relative
        for coordinate in point
    ]

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    hands.close()
    raise RuntimeError("Camera unavailable")

print("Confidence diagnostic started. Press Q to exit.")

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            features = extract_features(hand)

            if features is not None:

                data = pd.DataFrame(
                    [features],
                    columns=feature_columns
                )

                probabilities = model.predict_proba(data)[0]

                prediction = model.classes_[
                    np.argmax(probabilities)
                ]

                confidence = np.max(probabilities) * 100

                cv2.putText(
                    frame,
                    f"Prediction: {prediction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Confidence: {confidence:.1f}%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                for i, class_name in enumerate(model.classes_):

                    text = (
                        f"{class_name}: "
                        f"{probabilities[i] * 100:.1f}%"
                    )

                    cv2.putText(
                        frame,
                        text,
                        (20, 125 + i * 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow("SignBridge Confidence Diagnostic", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print("Diagnostic stopped.")
