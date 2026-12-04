
from collections import deque, Counter


class GestureEngine:

    def __init__(
        self,
        window_size=7,
        confidence_threshold=75
    ):

        self.prediction_history = deque(
            maxlen=window_size
        )

        self.confidence_threshold = confidence_threshold

    def process_prediction(
        self,
        prediction,
        confidence
    ):

        # Reject low-confidence predictions
        if confidence < self.confidence_threshold:
            return "UNKNOWN"

        # Store recent predictions
        self.prediction_history.append(prediction)

        if not self.prediction_history:
            return "UNKNOWN"

        # Find most frequent prediction
        counts = Counter(self.prediction_history)

        stable_gesture, frequency = counts.most_common(1)[0]

        # Require majority agreement
        if frequency >= 4:
            return stable_gesture

        return "PROCESSING"


# Test the engine
if __name__ == "__main__":

    engine = GestureEngine()

    test_predictions = [
        ("POSE_OPEN", 90),
        ("POSE_OPEN", 92),
        ("POSE_FIST", 88),
        ("POSE_OPEN", 91),
        ("POSE_OPEN", 89),
        ("POSE_OPEN", 95),
        ("POSE_OPEN", 90)
    ]

    for prediction, confidence in test_predictions:

        result = engine.process_prediction(
            prediction,
            confidence
        )

        print(
            f"Prediction: {prediction} | "
            f"Confidence: {confidence}% | "
            f"Stable: {result}"
        )
