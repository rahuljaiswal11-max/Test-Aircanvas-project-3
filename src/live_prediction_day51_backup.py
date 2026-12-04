
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from gesture_engine import GestureEngine
from gesture_history import GestureHistory


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" / "signbridge_model.pkl"
)

EXPECTED_CLASSES = {
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
}


# ==========================================
# 2. LOAD THREE-CLASS MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]
classes = set(saved_data["classes"])

if len(feature_columns) != 63:
    raise ValueError("Expected exactly 63 features!")

if classes != EXPECTED_CLASSES:
    raise ValueError(
        f"Expected three classes, found: {classes}"
    )

print("\nSIGNBRIDGE AI - THREE CLASS MODEL")
print("--------------------------------")

print("Model loaded successfully!")

for gesture in sorted(classes):
    print("-", gesture)


# ==========================================
# 3. INITIALIZE MODULES
# ==========================================

gesture_engine = GestureEngine(
    window_size=7,
    confidence_threshold=75
)

gesture_history = GestureHistory(
    max_history=20
)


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
# 5. FEATURE EXTRACTION
# ==========================================

def extract_features(hand_landmarks):

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks.landmark
        ],
        dtype=np.float64
    )

    # Wrist-relative coordinates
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

    return features.tolist()


# ==========================================
# 6. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    hands.close()

    raise RuntimeError(
        "Could not open webcam!"
    )

print("\nLive three-class prediction started.")
print("Press Q to exit.")


# ==========================================
# 7. LIVE PREDICTION
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        prediction = "UNKNOWN"
        stable_prediction = "UNKNOWN"
        confidence = 0.0

        if results.multi_hand_landmarks:

            hand_landmarks = (
                results.multi_hand_landmarks[0]
            )

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_features(
                hand_landmarks
            )

            if features is not None:

                input_data = pd.DataFrame(
                    [features],
                    columns=feature_columns
                )

                # Model prediction
                prediction = model.predict(
                    input_data
                )[0]

                probabilities = model.predict_proba(
                    input_data
                )[0]

                confidence = (
                    np.max(probabilities) * 100
                )

                # Stable prediction
                stable_prediction = (
                    gesture_engine.process_prediction(
                        prediction,
                        confidence
                    )
                )

                # Clear old prediction history
                # after a low-confidence frame
                if confidence < 75:
                    gesture_engine.prediction_history.clear()

                # Save only confirmed gestures
                gesture_history.add_gesture(
                    stable_prediction
                )

            else:

                gesture_engine.prediction_history.clear()

        else:

            # Clear previous prediction when hand disappears
            gesture_engine.prediction_history.clear()

            cv2.putText(
                frame,
                "SHOW YOUR HAND",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )


        # ==================================
        # 8. DISPLAY PREDICTION
        # ==================================

        if prediction != "UNKNOWN":

            cv2.putText(
                frame,
                f"Raw: {prediction}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Gesture: {stable_prediction}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.1f}%",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )


        # ==================================
        # 9. DISPLAY GESTURE LEGEND
        # ==================================

        cv2.putText(
            frame,
            "OPEN: Palm",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "FIST: Closed Hand",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "THUMBS UP: Thumb Up",
            (20, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )


        # ==================================
        # 10. GESTURE HISTORY
        # ==================================

        cv2.putText(
            frame,
            "GESTURE HISTORY",
            (20, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        recent_history = list(
            gesture_history.history
        )[-5:]

        for index, record in enumerate(
            reversed(recent_history)
        ):

            text = (
                f"{record['gesture']} - "
                f"{record['time']}"
            )

            cv2.putText(
                frame,
                text,
                (20, 265 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )


        # ==================================
        # 11. DISPLAY WINDOW
        # ==================================

        cv2.imshow(
            "SignBridge AI - Three Class Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("\nLive prediction stopped.")

    gesture_history.show_history()
