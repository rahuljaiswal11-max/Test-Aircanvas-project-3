
from datetime import datetime
from collections import deque


class GestureHistory:

    def __init__(self, max_history=20):

        self.history = deque(
            maxlen=max_history
        )

    def add_gesture(self, gesture):

        if gesture in ["UNKNOWN", "PROCESSING"]:
            return

        # Avoid duplicate consecutive gestures
        if self.history:
            if self.history[-1]["gesture"] == gesture:
                return

        record = {
            "gesture": gesture,
            "time": datetime.now().strftime("%H:%M:%S")
        }

        self.history.append(record)

        print(
            f"Gesture saved: {gesture} at {record['time']}"
        )

    def show_history(self):

        print("\nSIGNBRIDGE AI - GESTURE HISTORY")
        print("--------------------------------")

        if not self.history:
            print("No gestures recorded.")
            return

        for index, record in enumerate(
            self.history,
            start=1
        ):

            print(
                f"{index}. {record['gesture']} "
                f"| {record['time']}"
            )


# Test
if __name__ == "__main__":

    history = GestureHistory()

    history.add_gesture("POSE_OPEN")
    history.add_gesture("POSE_OPEN")
    history.add_gesture("POSE_FIST")
    history.add_gesture("POSE_OPEN")

    history.show_history()
