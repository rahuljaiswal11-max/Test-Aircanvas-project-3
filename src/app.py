import streamlit as st
import streamlit.components.v1 as components
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import hashlib

from pathlib import Path
from datetime import datetime


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "signbridge_model.pkl"

st.set_page_config(
    page_title="SignBridge AI | Gesture Intelligence",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PREMIUM UI THEME
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080E19;
    --panel: #111C2D;
    --panel-2: #17263A;
    --border: #293B52;
    --teal: #38D9C5;
    --blue: #6C91FF;
    --text: #F4F7FC;
    --muted: #9AAABD;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101B2B, #0A1422);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div {
    padding-top: 1.6rem;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 2.2rem 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -0.6px;
}

/* SIDEBAR */

.sidebar-brand {
    padding: 12px 4px 24px;
}

.sidebar-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    color: white;
}

.sidebar-caption {
    color: var(--muted);
    font-size: 12px;
    margin-top: 6px;
    letter-spacing: 0.4px;
}

[data-testid="stRadio"] > div {
    gap: 8px;
}

[data-testid="stRadio"] label {
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 9px 12px;
    background: rgba(255,255,255,0.025);
    transition: all 0.2s ease;
}

[data-testid="stRadio"] label:hover {
    background: rgba(56,217,197,0.09);
    border-color: rgba(56,217,197,0.3);
}

/* GENERAL HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px;
    border-radius: 23px;
    border: 1px solid #285467;
    background:
        radial-gradient(circle at 88% 12%, #22606B 0%, transparent 36%),
        linear-gradient(125deg, #142A42, #103B45);
    margin-bottom: 32px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.18);
}

.hero-badge {
    display: inline-block;
    background: rgba(56,217,197,0.12);
    border: 1px solid rgba(56,217,197,0.32);
    color: var(--teal);
    padding: 8px 14px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.3px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    color: white;
    font-size: clamp(32px, 5vw, 49px);
    font-weight: 700;
    line-height: 1.2;
    margin-top: 19px;
}

.hero-description {
    color: #D0DCEB;
    max-width: 700px;
    font-size: 16px;
    line-height: 1.8;
    margin-top: 13px;
}

.hero-footer {
    color: #83DCCF;
    font-size: 12px;
    letter-spacing: 1px;
    font-weight: 600;
    margin-top: 25px;
}

/* PAGE HEADINGS */

.section-label {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
    text-transform: uppercase;
}

.section-description {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    margin-top: -8px;
    margin-bottom: 24px;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192A40, #111C2D);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    transition: border-color 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #3A6673;
}

[data-testid="stMetricLabel"] {
    color: #AAB9CC !important;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    min-height: 44px;
    border-radius: 11px;
    border: 1px solid #326171;
    background: linear-gradient(110deg, #17404D, #205363);
    color: white;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #246273;
    border-color: var(--teal);
    color: white;
    transform: translateY(-1px);
}

/* CAMERA AND IMAGES */

[data-testid="stCameraInput"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 14px;
}

[data-testid="stImage"] img {
    border-radius: 13px;
}

/* ALERTS AND TABLES */

[data-testid="stAlert"] {
    border-radius: 13px;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 13px;
    overflow: hidden;
}

hr {
    border-color: var(--border);
}

/* PROGRESS */

.stProgress > div > div > div {
    background-color: var(--teal);
}

/* FOOTER */

.footer {
    text-align: center;
    border-top: 1px solid var(--border);
    margin-top: 42px;
    padding-top: 20px;
    color: #8292A7;
    font-size: 12px;
    line-height: 1.8;
}

/* =====================================================
   PREMIUM DASHBOARD DESIGN
   ===================================================== */

.sb-dash-kicker {
    color: #51E0CC;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.4px;
    margin: 2px 0 10px;
    text-transform: uppercase;
}

.sb-dash-hero {
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(83,224,204,.25);
    border-radius: 25px;
    padding: 30px 32px;
    background:
        radial-gradient(circle at 82% 25%, rgba(56,217,197,.19), transparent 27%),
        radial-gradient(circle at 100% 100%, rgba(108,145,255,.18), transparent 37%),
        linear-gradient(115deg,#101D31 0%,#132D40 58%,#102C3B 100%);
    box-shadow: 0 18px 55px rgba(0,0,0,.22);
    margin: 4px 0 25px;
}

.sb-hero-grid {
    display: grid;
    grid-template-columns: minmax(0,1.5fr) minmax(190px,.7fr);
    gap: 24px;
    align-items: center;
}

.sb-hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 11px;
    border-radius: 30px;
    background: rgba(56,217,197,.10);
    border: 1px solid rgba(56,217,197,.28);
    color: #77EBDC;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.2px;
}

.sb-hero-title {
    font-family: 'Space Grotesk',sans-serif;
    font-size: clamp(30px,4.3vw,48px);
    line-height: 1.05;
    font-weight: 700;
    letter-spacing: -1.8px;
    color: #F7FBFF;
    margin: 17px 0 11px;
}

.sb-hero-copy {
    max-width: 690px;
    color: #B8C9D9;
    font-size: 14px;
    line-height: 1.8;
    margin: 0;
}

.sb-hero-foot {
    color: #7FE3D6;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-top: 21px;
}

.sb-orbit {
    min-height: 165px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
}

.sb-orbit-ring {
    width: 152px;
    height: 152px;
    border-radius: 50%;
    border: 1px solid rgba(106,229,215,.34);
    box-shadow:
        0 0 0 14px rgba(56,217,197,.035),
        0 0 0 29px rgba(108,145,255,.035),
        inset 0 0 35px rgba(56,217,197,.08);
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
}

.sb-orbit-ring:before,
.sb-orbit-ring:after {
    content: '';
    position: absolute;
    border-radius: 50%;
    border: 1px dashed rgba(108,145,255,.38);
    inset: 13px;
    transform: rotate(35deg);
}

.sb-orbit-ring:after {
    inset: -13px;
    border-color: rgba(56,217,197,.22);
    transform: rotate(-25deg);
}

.sb-orbit-symbol {
    font-size: 58px;
    filter: drop-shadow(0 5px 18px rgba(56,217,197,.25));
    z-index: 1;
}

.sb-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: #A8F0DF;
    font-size: 11px;
    font-weight: 700;
    margin-top: 16px;
}

.sb-dot {
    width: 7px;
    height: 7px;
    background: #54E3A9;
    border-radius: 50%;
    box-shadow: 0 0 12px #54E3A9;
}

.sb-section-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    margin: 4px 0 13px;
}

.sb-section-title {
    font-family: 'Space Grotesk',sans-serif;
    color: #F4F7FC;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -.4px;
    margin: 0;
}

.sb-section-note {
    color: #8FA2B8;
    font-size: 11px;
    margin: 4px 0 0;
}

.sb-kpi {
    height: 128px;
    padding: 17px 18px;
    border-radius: 17px;
    border: 1px solid #263B53;
    background: linear-gradient(145deg,rgba(26,43,65,.98),rgba(15,27,43,.98));
    box-shadow: 0 8px 25px rgba(0,0,0,.13);
    position: relative;
    overflow: hidden;
}

.sb-kpi:after {
    content: '';
    position: absolute;
    width: 95px;
    height: 95px;
    right: -34px;
    top: -38px;
    border-radius: 50%;
    background: rgba(56,217,197,.07);
}

.sb-kpi-label {
    font-size: 10px;
    color: #A7B8CB;
    font-weight: 800;
    letter-spacing: 1.1px;
    text-transform: uppercase;
}

.sb-kpi-value {
    font-family: 'Space Grotesk',sans-serif;
    color: #F8FBFF;
    font-size: 31px;
    line-height: 1.2;
    font-weight: 700;
    margin-top: 12px;
    letter-spacing: -1px;
}

.sb-kpi-foot {
    color: #7F94AA;
    font-size: 10px;
    margin-top: 7px;
}

.sb-kpi-icon {
    position: absolute;
    right: 16px;
    bottom: 15px;
    color: #5CDCCB;
    font-size: 21px;
    opacity: .9;
}

.sb-panel-label {
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #74DECF;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 7px;
}

.sb-panel-heading {
    font-family: 'Space Grotesk',sans-serif;
    font-size: 17px;
    color: #F3F7FC;
    font-weight: 700;
    margin-bottom: 4px;
}

.sb-muted {
    color: #91A5BA;
    font-size: 12px;
    line-height: 1.65;
}

.sb-latest-token {
    display: inline-block;
    border: 1px solid rgba(56,217,197,.25);
    background: rgba(56,217,197,.09);
    color: #80E8DB;
    padding: 7px 10px;
    border-radius: 9px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .5px;
    margin: 13px 0 9px;
}

.sb-latest-value {
    font-family: 'Space Grotesk',sans-serif;
    color: #F8FBFF;
    font-size: 30px;
    font-weight: 700;
    line-height: 1.15;
}

.sb-latest-meta {
    color: #8FA2B8;
    font-size: 11px;
    margin-top: 8px;
}

.sb-class-card {
    padding: 15px 16px;
    border-radius: 15px;
    border: 1px solid #2A4058;
    background: rgba(18,31,48,.8);
    min-height: 105px;
}

.sb-class-mark {
    font-size: 18px;
    margin-bottom: 8px;
}

.sb-class-title {
    font-size: 12px;
    font-weight: 800;
    color: #F4F7FC;
}

.sb-class-code {
    font-family: monospace;
    font-size: 10px;
    color: #6FDCCE;
    margin-top: 5px;
}

.sb-table-note {
    color: #8296AC;
    font-size: 11px;
    margin-top: 8px;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 24px;
        border-radius: 17px;
    }

    .hero-title {
        font-size: 32px;
    }

    .sb-hero-grid {
        grid-template-columns: 1fr;
    }

    .sb-orbit {
        display: none;
    }

    .sb-dash-hero {
        padding: 23px;
    }

    .sb-kpi {
        height: 112px;
        padding: 14px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model(model_path):

    bundle = joblib.load(model_path)

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    return model, feature_columns


try:

    model, feature_columns = load_model(str(MODEL_PATH))

    model_classes = list(model.classes_)

    expected_classes = {
        "POSE_OPEN",
        "POSE_FIST",
        "POSE_THUMBS_UP"
    }

    if set(model_classes) != expected_classes:
        raise ValueError(
            "Model must contain all three expected classes."
        )

    if len(feature_columns) != 63:
        raise ValueError(
            "Expected 63 model features."
        )

except Exception as error:

    st.error("Unable to load SignBridge AI model.")

    with st.expander("Technical details"):
        st.exception(error)

    st.stop()


# =========================================================
# 4. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# =========================================================
# 5. CONSTANTS AND HELPER FUNCTIONS
# =========================================================

GESTURE_NAMES = [
    "POSE_OPEN",
    "POSE_FIST",
    "POSE_THUMBS_UP"
]


def render_page_header(eyebrow, title, description):

    st.markdown(
        f"""
        <div class="section-label">{eyebrow}</div>
        <h1>{title}</h1>
        <p class="section-description">{description}</p>
        """,
        unsafe_allow_html=True
    )


def render_footer():

    st.markdown(
        """
        <div class="footer">
        SignBridge AI | Experimental ML Gesture Recognition<br>
        Built with Python, MediaPipe, OpenCV and Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


def calculate_statistics(history):

    counts = {
        gesture: sum(
            record["Gesture"] == gesture
            for record in history
        )
        for gesture in GESTURE_NAMES
    }

    total = len(history)

    average = (
        np.mean([
            item["Confidence"]
            for item in history
        ])
        if history else 0
    )

    return counts, total, average


def get_normalized_features(hand_landmarks):

    landmarks = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand_landmarks.landmark
    ], dtype=np.float32)

    # Wrist-relative normalization

    landmarks = landmarks - landmarks[0]

    # Maximum Euclidean distance scaling

    scale = np.max(
        np.linalg.norm(landmarks, axis=1)
    )

    if not np.isfinite(scale) or scale <= 0:
        return None

    landmarks = landmarks / scale

    features = landmarks.flatten()

    if len(features) != 63:
        return None

    if not np.all(np.isfinite(features)):
        return None

    return features


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">🤟 SignBridge AI</div>
            <div class="sidebar-caption">
                Gesture Intelligence Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose module",
        [
            "Dashboard",
            "Gesture Recognition",
            "Analytics",
            "Prediction History",
            "Air Writing Studio",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.success("● Machine Learning Model Loaded")

    st.caption("MODEL INFORMATION")

    st.write("**Algorithm:** Random Forest")
    st.write("**Classes:** 3")
    st.write("**Features:** 63")
    st.write("**Landmarks:** 21")
    st.write("**Framework:** MediaPipe")

    st.divider()

    st.caption("SESSION CONTROLS")

    if st.button(
        "Clear Session History",
        use_container_width=True
    ):

        st.session_state.history = []
        st.session_state.latest_result = None
        st.session_state.last_image_hash = None

        st.rerun()

    st.caption(
        "Prediction records are stored in the current "
        "Streamlit session."
    )


# =========================================================
# 7. COMMON ANALYTICS
# =========================================================

history = st.session_state.history

gesture_counts, total_count, average_confidence = (
    calculate_statistics(history)
)

open_count = gesture_counts["POSE_OPEN"]
fist_count = gesture_counts["POSE_FIST"]
thumbs_up_count = gesture_counts["POSE_THUMBS_UP"]


# =========================================================
# 8. PREMIUM DASHBOARD
# =========================================================

if page == "Dashboard":

    # HERO SECTION

    st.markdown(
        '<div class="sb-dash-kicker">SIGNBRIDGE AI / SYSTEM OVERVIEW</div>'
        '<div class="sb-dash-hero">'
        '<div class="sb-hero-grid">'
        '<div>'
        '<div class="sb-hero-tag">✦ EXPERIMENTAL GESTURE INTELLIGENCE</div>'
        '<div class="sb-hero-title">'
        'Human gestures.<br>Machine understanding.'
        '</div>'
        '<p class="sb-hero-copy">'
        'A computer-vision workspace that turns hand landmarks '
        'into three experimental pose predictions. Explore '
        'recognition activity, inspect confidence scores, and '
        'monitor your current session.'
        '</p>'
        '<div class="sb-hero-foot">'
        'MEDIAPIPE &nbsp; / &nbsp; RANDOM FOREST '
        '&nbsp; / &nbsp; 21 HAND LANDMARKS'
        '</div>'
        '</div>'
        '<div class="sb-orbit">'
        '<div style="text-align:center">'
        '<div class="sb-orbit-ring">'
        '<div class="sb-orbit-symbol">🤟</div>'
        '</div>'
        '<div class="sb-status">'
        '<span class="sb-dot"></span> MODEL LOADED · READY'
        '</div>'
        '</div>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # PERFORMANCE METRICS

    st.markdown(
        """
        <div class="sb-section-top">
            <div>
                <div class="sb-section-title">
                    Performance at a glance
                </div>
                <div class="sb-section-note">
                    Live values from this Streamlit session
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    active_classes = sum(
        value > 0 for value in gesture_counts.values()
    )

    confidence_value = (
        f"{average_confidence:.1f}%"
        if total_count else "—"
    )

    metric_specs = [
        (
            "TOTAL PREDICTIONS",
            str(total_count),
            "Processed in this session",
            "↗"
        ),
        (
            "ACTIVE POSE CLASSES",
            f"{active_classes}/3",
            "Classes seen in this session",
            "⌘"
        ),
        (
            "AVG. MODEL PROBABILITY",
            confidence_value,
            "Mean confidence of predictions",
            "◎"
        ),
        (
            "HAND LANDMARKS",
            "21",
            "Tracked points · 63 input values",
            "✣"
        ),
    ]

    metric_cols = st.columns(4)

    for col, (label, value, foot, symbol) in zip(
        metric_cols, metric_specs
    ):

        with col:

            st.markdown(
                f"""
                <div class="sb-kpi">
                    <div class="sb-kpi-label">{label}</div>
                    <div class="sb-kpi-value">{value}</div>
                    <div class="sb-kpi-foot">{foot}</div>
                    <div class="sb-kpi-icon">{symbol}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div style="height:18px"></div>',
        unsafe_allow_html=True
    )

    # ANALYTICS AND LATEST PREDICTION

    chart_col, latest_col = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    with chart_col:

        st.markdown(
            """
            <div class="sb-panel-label">
                SESSION ANALYTICS
            </div>
            <div class="sb-panel-heading">
                Gesture distribution
            </div>
            <div class="sb-muted">
                Number of predictions recorded for each supported pose.
            </div>
            """,
            unsafe_allow_html=True
        )

        distribution = pd.DataFrame({
            "Gesture": [
                "Open Palm",
                "Closed Fist",
                "Thumbs Up"
            ],
            "Predictions": [
                open_count,
                fist_count,
                thumbs_up_count
            ]
        })

        st.bar_chart(
            distribution.set_index("Gesture"),
            color="#43D9C6",
            height=220
        )

    with latest_col:

        latest = st.session_state.latest_result

        st.markdown(
            """
            <div class="sb-panel-label">
                LATEST EVENT
            </div>
            <div class="sb-panel-heading">
                Recognition snapshot
            </div>
            <div class="sb-muted">
                Most recent prediction produced by the recognition studio.
            </div>
            """,
            unsafe_allow_html=True
        )

        if latest:

            gesture = str(latest["Gesture"])
            confidence = float(latest["Confidence"])
            time_label = str(latest["Time"])

            display_gesture = (
                gesture.replace("POSE_", "").replace("_", " ")
            )

            st.markdown(
                f"""
                <div class="sb-latest-token">
                    ● PREDICTION COMPLETE
                </div>
                <div class="sb-latest-value">
                    {display_gesture}
                </div>
                <div class="sb-latest-meta">
                    {gesture} &nbsp; · &nbsp; {time_label}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("**Model probability**")

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.markdown(
                f"""
                <div class="sb-latest-meta">
                    {confidence:.2f}% confidence ·
                    not a measure of test accuracy
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div style="padding:22px 0 6px">
                    <div style="font-size:31px;margin-bottom:8px">
                        ⌁
                    </div>
                    <div style="
                        color:#F3F7FC;
                        font-weight:700;
                        font-size:14px">
                        No recognition events yet
                    </div>
                    <div class="sb-muted" style="margin-top:7px">
                        Open Gesture Recognition and capture a clear
                        hand pose. Your latest result will appear here.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div style="height:23px"></div>',
        unsafe_allow_html=True
    )

    # SUPPORTED POSE LIBRARY

    class_head, class_note = st.columns([1, 1])

    with class_head:

        st.markdown(
            '<div class="sb-section-title">Supported pose library</div>',
            unsafe_allow_html=True
        )

    with class_note:

        st.markdown(
            """
            <div style="
                text-align:right;
                color:#8296AC;
                font-size:11px;
                padding-top:5px">
                3 experimental static classes
            </div>
            """,
            unsafe_allow_html=True
        )

    class_cols = st.columns(3)

    class_specs = [
        (
            "✋",
            "OPEN PALM",
            "POSE_OPEN",
            "Open hand pose"
        ),
        (
            "✊",
            "CLOSED FIST",
            "POSE_FIST",
            "Closed hand pose"
        ),
        (
            "👍",
            "THUMBS UP",
            "POSE_THUMBS_UP",
            "Thumb-up pose"
        ),
    ]

    for col, (symbol, title, code, description) in zip(
        class_cols, class_specs
    ):

        with col:

            st.markdown(
                f"""
                <div class="sb-class-card">
                    <div class="sb-class-mark">{symbol}</div>
                    <div class="sb-class-title">{title}</div>
                    <div class="sb-class-code">{code}</div>
                    <div class="sb-muted" style="margin-top:6px">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div style="height:23px"></div>',
        unsafe_allow_html=True
    )

    # RECENT ACTIVITY

    st.markdown(
        """
        <div class="sb-section-top">
            <div>
                <div class="sb-section-title">
                    Recent activity
                </div>
                <div class="sb-section-note">
                    Latest five events from the current session
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if history:

        recent = pd.DataFrame(
            history[-5:][::-1]
        )

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                )
            }
        )

    else:

        st.info(
            "No activity recorded in this session. "
            "Your predictions will appear here after the first capture."
        )

    st.markdown(
        """
        <div class="sb-table-note">
            Note: session activity is temporary and is cleared
            when the Streamlit session resets or the history is cleared.
        </div>
        """,
        unsafe_allow_html=True
    )

    render_footer()


# =========================================================
# 9. GESTURE RECOGNITION
# =========================================================

elif page == "Gesture Recognition":

    render_page_header(
        "COMPUTER VISION",
        "Gesture Recognition Studio",
        "Capture a hand image and classify one of the "
        "three supported experimental hand poses."
    )

    st.info(
        "Supported classes: POSE_OPEN • POSE_FIST • POSE_THUMBS_UP"
    )

    st.markdown("### Camera Capture")

    st.write(
        "Position your hand clearly inside the camera frame "
        "and capture a snapshot."
    )

    captured_image = st.camera_input(
        "Capture Hand Gesture",
        key="gesture_camera"
    )

    if captured_image is not None:

        image_bytes = captured_image.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if image_hash == st.session_state.last_image_hash:

            st.info(
                "This image has already been processed. "
                "Capture a new image to make another prediction."
            )

            if st.session_state.latest_result:

                previous = st.session_state.latest_result

                st.success(
                    f"Last detected gesture: {previous['Gesture']}"
                )

                st.metric(
                    "Last confidence",
                    f"{previous['Confidence']:.2f}%"
                )

        else:

            with st.spinner(
                "Detecting hand landmarks and predicting gesture..."
            ):

                image_array = np.frombuffer(
                    image_bytes,
                    dtype=np.uint8
                )

                image = cv2.imdecode(
                    image_array,
                    cv2.IMREAD_COLOR
                )

                if image is None:

                    st.error(
                        "Could not read the captured image. "
                        "Please capture another image."
                    )

                else:

                    rgb_image = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_hands = mp.solutions.hands
                    mp_drawing = mp.solutions.drawing_utils

                    try:

                        with mp_hands.Hands(
                            static_image_mode=True,
                            max_num_hands=1,
                            min_detection_confidence=0.5
                        ) as hands:

                            results = hands.process(rgb_image)

                        if not results.multi_hand_landmarks:

                            st.session_state.last_image_hash = image_hash

                            st.warning(
                                "No hand detected. Keep your full hand "
                                "visible and try again."
                            )

                        else:

                            hand_landmarks = (
                                results.multi_hand_landmarks[0]
                            )

                            annotated_image = rgb_image.copy()

                            mp_drawing.draw_landmarks(
                                annotated_image,
                                hand_landmarks,
                                mp_hands.HAND_CONNECTIONS
                            )

                            st.divider()

                            st.markdown(
                                "### Hand Landmark Visualization"
                            )

                            original_col, landmark_col = st.columns(2)

                            with original_col:

                                st.image(
                                    rgb_image,
                                    caption="Original Capture",
                                    use_container_width=True
                                )

                            with landmark_col:

                                st.image(
                                    annotated_image,
                                    caption="21 Detected Hand Landmarks",
                                    use_container_width=True
                                )

                            # Preserve the original 63-feature pipeline.

                            features = get_normalized_features(
                                hand_landmarks
                            )

                            if features is None:

                                st.warning(
                                    "Invalid landmark coordinates. "
                                    "Please capture another image."
                                )

                            else:

                                input_data = pd.DataFrame(
                                    [features],
                                    columns=feature_columns
                                )

                                # Random Forest prediction

                                prediction = model.predict(
                                    input_data
                                )[0]

                                probabilities = model.predict_proba(
                                    input_data
                                )[0]

                                confidence = float(
                                    np.max(probabilities) * 100
                                )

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

                                st.divider()

                                st.markdown("### Recognition Result")

                                result_col, confidence_col = st.columns(2)

                                with result_col:

                                    st.success(
                                        f"Detected Gesture: {prediction}"
                                    )

                                with confidence_col:

                                    st.metric(
                                        "Prediction Confidence",
                                        f"{confidence:.2f}%"
                                    )

                                st.progress(
                                    min(
                                        max(
                                            int(round(confidence)),
                                            0
                                        ),
                                        100
                                    ) / 100
                                )

                                if confidence < 60:

                                    st.warning(
                                        "Low confidence. Try improving "
                                        "hand visibility and lighting."
                                    )

                                else:

                                    st.success(
                                        "Model probability is above "
                                        "the 60% display threshold."
                                    )

                                st.caption(
                                    "Confidence is the model probability "
                                    "score, not independent test accuracy."
                                )

                                st.markdown("### Class Probability")

                                probability_df = pd.DataFrame({
                                    "Gesture": model_classes,
                                    "Probability": probabilities * 100
                                })

                                st.bar_chart(
                                    probability_df.set_index("Gesture"),
                                    color="#6C91FF"
                                )

                    except Exception as error:

                        st.error(
                            "Gesture processing failed. "
                            "Please try another image."
                        )

                        with st.expander("Technical details"):
                            st.exception(error)

    render_footer()


# =========================================================
# 10. ANALYTICS
# =========================================================

elif page == "Analytics":

    render_page_header(
        "PERFORMANCE INSIGHTS",
        "Gesture Analytics",
        "Explore prediction distribution, activity and confidence."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Predictions", total_count)
    c2.metric("POSE_OPEN", open_count)
    c3.metric("POSE_FIST", fist_count)
    c4.metric("POSE_THUMBS_UP", thumbs_up_count)

    st.divider()

    if history:

        analytics_df = pd.DataFrame(history)

        left, right = st.columns(2)

        with left:

            st.markdown("### Gesture Distribution")

            gesture_data = (
                analytics_df["Gesture"]
                .value_counts()
                .reindex(GESTURE_NAMES, fill_value=0)
                .rename_axis("Gesture")
                .to_frame("Count")
            )

            st.bar_chart(
                gesture_data,
                color="#38D9C5"
            )

        with right:

            st.markdown("### Confidence Trend")

            confidence_data = analytics_df[
                ["Time", "Confidence"]
            ].copy()

            confidence_data["Prediction"] = range(
                1, len(confidence_data) + 1
            )

            st.line_chart(
                confidence_data.set_index("Prediction")[
                    ["Confidence"]
                ],
                color="#6C91FF"
            )

        st.divider()

        st.markdown("### Gesture Percentages")

        for gesture in GESTURE_NAMES:

            count = gesture_counts[gesture]

            percentage = (
                count / total_count * 100
                if total_count else 0
            )

            st.write(
                f"**{gesture}** — {percentage:.1f}%"
            )

            st.progress(percentage / 100)

        st.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
        )

    else:

        st.info(
            "No prediction data available. Capture hand gestures "
            "to generate analytics."
        )

    render_footer()


# =========================================================
# 11. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    render_page_header(
        "ACTIVITY RECORDS",
        "Prediction History",
        "Review captured gesture predictions and export your records."
    )

    if history:

        history_df = pd.DataFrame(history)

        st.metric(
            "Recorded Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇ Download CSV Report",
            data=csv_data,
            file_name="signbridge_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.info(
            "History is stored in the current Streamlit session, "
            "not in permanent database storage."
        )

    else:

        st.info(
            "No prediction records available yet. "
            "Capture a gesture to create your first record."
        )

    render_footer()


# =========================================================
# 12. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    render_page_header(
        "PROJECT INFORMATION",
        "About SignBridge AI",
        "An experimental machine-learning hand pose recognition project."
    )

    st.markdown("### Project Description")

    st.write(
        "SignBridge AI is an experimental hand gesture recognition "
        "application that uses MediaPipe landmarks and a trained "
        "Random Forest classifier."
    )

    st.divider()

    st.markdown("### Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        st.markdown("**Programming**")
        st.write("Python")
        st.write("NumPy")
        st.write("Pandas")

    with tech2:

        st.markdown("**Computer Vision**")
        st.write("OpenCV")
        st.write("MediaPipe")
        st.write("21 Hand Landmarks")

    with tech3:

        st.markdown("**Machine Learning**")
        st.write("Scikit-learn")
        st.write("Random Forest")
        st.write("63 Features")

    st.divider()

    st.markdown("### Supported Recognition Classes")

    gesture1, gesture2, gesture3 = st.columns(3)

    with gesture1:
        st.metric("Open Palm", "POSE_OPEN")

    with gesture2:
        st.metric("Closed Fist", "POSE_FIST")

    with gesture3:
        st.metric("Thumbs Up", "POSE_THUMBS_UP")

    st.divider()

    st.markdown("### Model Architecture")

    st.write("**Input:** 21 MediaPipe hand landmarks")
    st.write("**Feature representation:** 63 normalized numerical features")
    st.write("**Classifier:** Random Forest")
    st.write("**Output:** Three experimental static hand pose classes")

    st.divider()

    st.markdown("### Project Scope and Limitations")

    st.warning(
        "This is an experimental static hand pose classifier. "
        "It is not a complete Indian Sign Language (ISL) translator."
    )

    st.markdown("### Future Development")

    st.write("• More independently validated gesture classes")
    st.write("• Improved recognition robustness")
    st.write("• Multi-hand recognition")
    st.write("• Temporal gesture recognition")
    st.write("• Permanent prediction storage")
    st.write("• Further Indian Sign Language research")

    render_footer()


# =========================================================
# 13. ENGLISH AIR WRITING STUDIO
# =========================================================

elif page == "Air Writing Studio":

    render_page_header(
        "INTERACTIVE COMPUTER VISION",
        "English Air Writing Studio",
        "Write English letters and words in the air using your index finger."
    )

    air_writing_file = (
        Path(__file__).resolve().parent / "air_writing.html"
    )

    if air_writing_file.is_file():

        try:
            html_content = air_writing_file.read_text(
                encoding="utf-8"
            )

            components.html(
                html_content,
                height=1650,
                scrolling=True
            )

        except OSError as error:

            st.error("Unable to read the Air Writing module.")

            with st.expander("Technical details"):
                st.exception(error)

    else:

        st.error(
            "Air Writing module not found. "
            "Make sure src/air_writing.html exists."
        )

    st.info(
        "Air Writing uses your browser camera and browser-based "
        "hand tracking. Allow camera permission when prompted. "
        "English handwriting OCR is experimental; review the text "
        "before copying or downloading."
    )

    render_footer()