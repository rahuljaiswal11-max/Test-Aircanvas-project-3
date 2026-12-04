
# SIGNBRIDGE AI
# Gesture to Text Converter

GESTURE_TEXT = {
    "POSE_OPEN": "HELLO",
    "POSE_FIST": "STOP",
    "POSE_THUMBS_UP": "GOOD"
}


def convert_gesture(gesture):

    return GESTURE_TEXT.get(
        gesture,
        "UNKNOWN GESTURE"
    )


if __name__ == "__main__":

    print("\nSIGNBRIDGE AI - GESTURE TO TEXT")
    print("--------------------------------")

    for gesture in GESTURE_TEXT:

        text = convert_gesture(gesture)

        print(f"{gesture}  ->  {text}")
