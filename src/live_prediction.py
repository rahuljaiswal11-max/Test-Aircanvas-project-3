
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path

from gesture_engine import GestureEngine
from gesture_history import GestureHistory
from gesture_to_text import convert_gesture


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

EXPECTED_CLASSES = {
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
}

CONFIDENCE_THRESHOLD = 75


# ==========================================
# 2. LOAD MODEL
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
    raise ValueError(f"Unexpected classes: {classes}")

print("\nSIGNBRIDGE AI - COMPLETE LIVE SYSTEM")
print("=" * 50)
print("Model loaded successfully!")

for gesture in sorted(classes):
    print("-", gesture)


# ==========================================
# 3. INITIALIZE MODULES
# ==========================================

gesture_engine = GestureEngine(
    window_size=7,
    confidence_threshold=CONFIDENCE_THRESHOLD
)

gesture_history = GestureHistory(
    max_history=20
)

sentence_words = []

last_added_gesture = None
last_added_time = 0

ADD_GESTURE_COOLDOWN = 1.5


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

    points = points - points[0]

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
# 6. UI FUNCTIONS
# ==========================================

def draw_text(
    frame,
    text,
    position,
    color=(255, 255, 255),
    scale=0.6,
    thickness=2
):

    cv2.putText(
        frame,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def display_panel(frame):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (355, 525),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0,
        frame
    )


# ==========================================
# 7. WEBCAM START
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    hands.close()

    raise RuntimeError("Could not open webcam!")

print("\nLive recognition started.")
print("Q/ESC = Exit")
print("C = Clear sentence")
print("SPACE = Add space")
print("BACKSPACE = Remove last word")

prev_time = time.time()
fps = 0.0


# ==========================================
# 8. LIVE PREDICTION
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Camera frame error.")
            break

        frame = cv2.flip(frame, 1)

        # FPS calculation
        current_time = time.time()
        elapsed = current_time - prev_time

        if elapsed > 0:
            instant_fps = 1.0 / elapsed

            fps = (
                0.9 * fps + 0.1 * instant_fps
                if fps > 0 else instant_fps
            )

        prev_time = current_time

        # MediaPipe
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        prediction = "UNKNOWN"
        stable_prediction = "UNKNOWN"
        gesture_text = "WAITING..."
        confidence = 0.0

        hand_count = (
            len(results.multi_hand_landmarks)
            if results.multi_hand_landmarks
            else 0
        )

        # ==================================
        # 9. HAND DETECTION
        # ==================================

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_features(hand_landmarks)

            if features is not None:

                input_data = pd.DataFrame(
                    [features],
                    columns=feature_columns
                )

                prediction = model.predict(input_data)[0]

                probabilities = model.predict_proba(input_data)[0]

                confidence = np.max(probabilities) * 100

                stable_prediction = (
                    gesture_engine.process_prediction(
                        prediction,
                        confidence
                    )
                )

                # Convert only stable gestures
                if stable_prediction not in [
                    "UNKNOWN",
                    "PROCESSING"
                ]:

                    gesture_text = convert_gesture(
                        stable_prediction
                    )

                    gesture_history.add_gesture(
                        stable_prediction
                    )

                    # Add word only once per gesture cooldown
                    if (
                        stable_prediction != last_added_gesture
                        or current_time - last_added_time
                        >= ADD_GESTURE_COOLDOWN
                    ):

                        sentence_words.append(gesture_text)

                        last_added_gesture = stable_prediction
                        last_added_time = current_time

            else:

                gesture_engine.prediction_history.clear()

        else:

            gesture_engine.prediction_history.clear()
            last_added_gesture = None


        # ==================================
        # 10. INTERFACE
        # ==================================

        display_panel(frame)

        draw_text(
            frame,
            "SIGNBRIDGE AI",
            (25, 42),
            (0, 255, 255),
            0.85
        )

        draw_text(
            frame,
            "LIVE GESTURE RECOGNITION",
            (25, 70),
            (255, 255, 255),
            0.45,
            1
        )

        status = (
            "HAND DETECTED"
            if hand_count > 0
            else "SHOW YOUR HAND"
        )

        status_color = (
            (0, 255, 0)
            if hand_count > 0
            else (0, 255, 255)
        )

        draw_text(
            frame,
            status,
            (25, 110),
            status_color
        )

        draw_text(
            frame,
            f"Hands: {hand_count}",
            (25, 145)
        )

        draw_text(
            frame,
            f"FPS: {fps:.1f}",
            (230, 145),
            (0, 255, 255)
        )

        # Prediction
        draw_text(
            frame,
            "PREDICTION",
            (25, 190),
            (0, 255, 255)
        )

        draw_text(
            frame,
            f"Raw: {prediction}",
            (25, 225),
            (255, 255, 255),
            0.5
        )

        draw_text(
            frame,
            f"Stable: {stable_prediction}",
            (25, 260),
            (0, 255, 0),
            0.5
        )

        draw_text(
            frame,
            f"Model score: {confidence:.1f}%",
            (25, 295),
            (255, 255, 255),
            0.5
        )

        # Gesture to text
        draw_text(
            frame,
            "CONVERTED TEXT",
            (25, 340),
            (0, 255, 255)
        )

        draw_text(
            frame,
            gesture_text,
            (25, 375),
            (0, 255, 0),
            0.8
        )

        # Sentence builder
        draw_text(
            frame,
            "SENTENCE",
            (25, 415),
            (0, 255, 255)
        )

        sentence = " ".join(sentence_words)

        if len(sentence) > 35:
            sentence_display = "..." + sentence[-32:]
        else:
            sentence_display = sentence

        draw_text(
            frame,
            sentence_display or "Waiting for gestures...",
            (25, 450),
            (255, 255, 255),
            0.5
        )

        # Recent history
        recent_history = list(
            gesture_history.history
        )[-3:]

        draw_text(
            frame,
            "RECENT GESTURES",
            (370, 40),
            (0, 255, 255)
        )

        for index, record in enumerate(
            reversed(recent_history)
        ):

            history_text = (
                f"{record['gesture']} {record['time']}"
            )

            draw_text(
                frame,
                history_text,
                (370, 75 + index * 30),
                (255, 255, 255),
                0.5,
                1
            )

        # Controls
        draw_text(
            frame,
            "Q: Exit | C: Clear | SPACE: Add space",
            (25, frame.shape[0] - 45),
            (255, 255, 255),
            0.45,
            1
        )

        draw_text(
            frame,
            "BACKSPACE: Remove last word",
            (25, frame.shape[0] - 20),
            (255, 255, 255),
            0.45,
            1
        )

        cv2.imshow(
            "SignBridge AI - Complete System",
            frame
        )

        # ==================================
        # 11. KEYBOARD CONTROLS
        # ==================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("c"):
            sentence_words.clear()
            print("Sentence cleared.")

        elif key == 32:
            sentence_words.append(" ")
            print("Space added.")

        elif key == 8:
            if sentence_words:
                sentence_words.pop()
                print("Last item removed.")


# ==========================================
# 12. CLEANUP
# ==========================================

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("\nLive prediction stopped.")

    gesture_history.show_history()

    print("\nFINAL GENERATED TEXT:")
    print("---------------------")
    print(" ".join(sentence_words))
