
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import hashlib

from datetime import datetime


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SignBridge AI | Gesture Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. PROFESSIONAL UI DESIGN
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background: #1b2432;
    border: 1px solid #344256;
    padding: 18px;
    border-radius: 12px;
}

.hero {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(120deg, #142b42, #173c48);
    border: 1px solid #31546a;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin-bottom: 5px;
}

.hero p {
    color: #c6d5e3;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/signbridge_model.pkl")


try:
    model_data = load_model()

    model = model_data["model"]
    feature_columns = model_data["feature_columns"]
    model_classes = list(model.classes_)

    expected_classes = {
        "POSE_OPEN",
        "POSE_FIST",
        "POSE_THUMBS_UP"
    }

    if set(model_classes) != expected_classes:
        st.error("Model does not contain all three gesture classes.")
        st.stop()

    if len(feature_columns) != 63:
        st.error("Invalid model features. Expected 63 features.")
        st.stop()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤟 SignBridge AI")
    st.caption("Hand Gesture Recognition Platform")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Module",
        [
            "Dashboard",
            "Gesture Recognition",
            "Analytics",
            "Prediction History",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.success("ML Model: Loaded")

    st.caption("Model: Random Forest")
    st.caption("Classes: 3")
    st.caption("Features: 63")
    st.caption("Landmarks: 21")
    st.caption("Framework: MediaPipe")

    st.divider()

    if st.button("Clear All History", use_container_width=True):

        st.session_state.history = []
        st.session_state.last_image_hash = None
        st.session_state.latest_result = None

        st.rerun()


# ==========================================
# 6. COMMON ANALYTICS
# ==========================================

history = st.session_state.history

total_count = len(history)

gesture_names = [
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
]

gesture_counts = {
    gesture: sum(
        item["Gesture"] == gesture
        for item in history
    )
    for gesture in gesture_names
}

open_count = gesture_counts["POSE_OPEN"]
fist_count = gesture_counts["POSE_FIST"]
thumbs_up_count = gesture_counts["POSE_THUMBS_UP"]

average_confidence = (
    np.mean([item["Confidence"] for item in history])
    if history else 0
)


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🤟 SignBridge AI</h1>
        <p>Intelligent Hand Gesture Recognition System</p>
        <p>Powered by MediaPipe and Random Forest Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.header("Project Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Total Predictions", total_count)
    c2.metric("POSE_OPEN", open_count)
    c3.metric("POSE_FIST", fist_count)
    c4.metric("THUMBS_UP", thumbs_up_count)
    c5.metric("Average Confidence", f"{average_confidence:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Gesture Distribution")

        distribution = pd.DataFrame({
            "Gesture": gesture_names,
            "Predictions": [
                open_count,
                fist_count,
                thumbs_up_count
            ]
        })

        st.bar_chart(
            distribution.set_index("Gesture")
        )

    with right:

        st.subheader("Latest Prediction")

        if st.session_state.latest_result:

            result = st.session_state.latest_result

            st.success(
                f"Gesture: {result['Gesture']}"
            )

            st.metric(
                "Confidence",
                f"{result['Confidence']:.2f}%"
            )

            st.caption(f"Time: {result['Time']}")

        else:

            st.info("No prediction available yet.")

    st.divider()

    st.subheader("Recent Activity")

    if history:

        st.dataframe(
            pd.DataFrame(history[-5:][::-1]),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No activity recorded yet.")


# ==========================================
# 8. GESTURE RECOGNITION
# ==========================================

elif page == "Gesture Recognition":

    st.title("📷 Gesture Recognition")

    st.write(
        "Capture a hand image to detect and classify "
        "your experimental hand gestures."
    )

    st.info(
        "Supported: POSE_OPEN, POSE_FIST and POSE_THUMBS_UP"
    )

    captured_image = st.camera_input(
        "Capture Hand Gesture"
    )

    if captured_image is not None:

        image_bytes = captured_image.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if image_hash == st.session_state.last_image_hash:

            st.info("This image has already been processed.")

            if st.session_state.latest_result:

                result = st.session_state.latest_result

                st.success(
                    f"Detected: {result['Gesture']}"
                )

                st.metric(
                    "Confidence",
                    f"{result['Confidence']:.2f}%"
                )

        else:

            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            )

            image = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

            if image is None:

                st.error("Unable to read captured image.")

            else:

                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                mp_hands = mp.solutions.hands
                mp_drawing = mp.solutions.drawing_utils

                with mp_hands.Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    min_detection_confidence=0.5
                ) as hands:

                    results = hands.process(rgb_image)

                if results.multi_hand_landmarks:

                    hand_landmarks = results.multi_hand_landmarks[0]

                    annotated_image = rgb_image.copy()

                    mp_drawing.draw_landmarks(
                        annotated_image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    st.subheader("Hand Landmark Visualization")

                    st.image(
                        annotated_image,
                        caption="21 Detected Hand Landmarks",
                        use_container_width=True
                    )

                    # Extract 21 landmarks
                    landmarks = np.array([
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks.landmark
                    ], dtype=np.float32)

                    # Normalize like training
                    landmarks = landmarks - landmarks[0]

                    scale = np.max(
                        np.linalg.norm(landmarks, axis=1)
                    )

                    if scale > 0:

                        landmarks = landmarks / scale

                        features = landmarks.flatten()

                        input_data = pd.DataFrame(
                            [features],
                            columns=feature_columns
                        )

                        # Prediction
                        prediction = model.predict(input_data)[0]

                        probabilities = model.predict_proba(
                            input_data
                        )[0]

                        confidence = float(
                            np.max(probabilities) * 100
                        )

                        # Save history
                        record = {
                            "Time": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "Gesture": str(prediction),
                            "Confidence": round(confidence, 2)
                        }

                        st.session_state.history.append(record)

                        st.session_state.latest_result = record

                        st.session_state.last_image_hash = image_hash

                        # Result
                        st.divider()

                        st.subheader("Prediction Result")

                        st.success(
                            f"Detected Gesture: {prediction}"
                        )

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                        if confidence < 60:

                            st.warning(
                                "Low confidence. Try a clearer hand position."
                            )

                        else:

                            st.success(
                                "Confidence is above the 60% display threshold."
                            )

                        # Probability chart
                        st.subheader("Class Probability")

                        probability_df = pd.DataFrame({
                            "Gesture": model_classes,
                            "Probability": probabilities * 100
                        })

                        st.bar_chart(
                            probability_df.set_index("Gesture")
                        )

                        st.caption(
                            "Confidence is the model probability score, "
                            "not the same as independent test accuracy."
                        )

                    else:

                        st.warning("Invalid landmark scale.")

                else:

                    st.warning(
                        "No hand detected. Keep your hand "
                        "clearly visible in the camera."
                    )


# ==========================================
# 9. ANALYTICS
# ==========================================

elif page == "Analytics":

    st.title("📊 Gesture Analytics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Predictions", total_count)
    c2.metric("POSE_OPEN", open_count)
    c3.metric("POSE_FIST", fist_count)
    c4.metric("POSE_THUMBS_UP", thumbs_up_count)

    if history:

        analytics_df = pd.DataFrame(history)

        st.divider()

        st.subheader("Gesture Distribution")

        gesture_data = (
            analytics_df["Gesture"]
            .value_counts()
            .reindex(gesture_names, fill_value=0)
            .rename_axis("Gesture")
            .to_frame("Count")
        )

        st.bar_chart(gesture_data)

        st.subheader("Confidence Trend")

        confidence_data = analytics_df[
            ["Time", "Confidence"]
        ].copy()

        st.line_chart(
            confidence_data.set_index("Time")
        )

        st.subheader("Gesture Percentages")

        for gesture in gesture_names:

            count = gesture_counts[gesture]

            percentage = (
                count / total_count * 100
                if total_count else 0
            )

            st.write(
                f"{gesture}: {percentage:.1f}%"
            )

            st.progress(percentage / 100)

        st.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
        )

    else:

        st.info("Capture gestures to generate analytics.")


# ==========================================
# 10. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download CSV Report",
            data=csv_data,
            file_name="signbridge_prediction_history.csv",
            mime="text/csv"
        )

        st.caption(
            "History is stored in the current Streamlit session, "
            "not in permanent database storage."
        )

    else:

        st.info("No predictions available yet.")


# ==========================================
# 11. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About SignBridge AI")

    st.markdown("""
    ### Project Description

    SignBridge AI is an experimental hand gesture
    recognition project built using Machine Learning.

    ### Technology Stack

    - Python
    - OpenCV
    - MediaPipe
    - NumPy
    - Pandas
    - Scikit-learn
    - Streamlit

    ### Current Recognition Classes

    - POSE_OPEN
    - POSE_FIST
    - POSE_THUMBS_UP

    ### Model Architecture

    - 21 MediaPipe hand landmarks
    - 63 normalized numerical features
    - Random Forest Classifier

    ### Current Scope

    The current version classifies three experimental static hand poses.
    It does not yet translate Indian Sign Language (ISL).

    ### Future Development

    - More verified gesture classes
    - Independent model validation
    - Multi-hand recognition
    - Temporal gesture recognition
    - Indian Sign Language research and development
    """)

    st.warning(
        "This is an experimental gesture classifier, "
        "not a complete Indian Sign Language translator."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "SignBridge AI | Experimental ML Gesture Recognition | "
    "Built with Python, MediaPipe and Streamlit"
)
