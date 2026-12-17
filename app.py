"""Streamlit interface for the motorcycle turn-safety prototype."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "risk_classifier.joblib"

st.set_page_config(page_title="Bike Turn Safety Prediction", page_icon="🏍️", layout="centered")
st.title("Bike Turn Safety Prediction")
st.caption("Experimental machine-learning prototype")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
except Exception as exc:  # Show a helpful message if the model file is incompatible/corrupt.
    st.error(f"Could not load the model artifact: {exc}")
    st.stop()

st.info(
    "This prototype uses manually entered values. It is not connected to live motorcycle sensors. "
    "The acceleration RMS proxy is calculated from the dataset; it is not a direct vibration-sensor reading."
)

with st.form("prediction_form"):
    speed = st.number_input(
        "Speed (km/h)", min_value=0.0, max_value=200.0, value=60.0, step=1.0
    )
    yaw_rate = st.number_input(
        "Yaw rate (rad/s)", min_value=-2.0, max_value=2.0, value=0.30, step=0.01
    )
    lean_angle = st.number_input(
        "Lean angle magnitude (degrees)", min_value=0.0, max_value=60.0, value=25.0, step=1.0
    )
    acceleration_rms_proxy = st.number_input(
        "Acceleration RMS proxy (m/s²)",
        min_value=0.0,
        max_value=15.0,
        value=2.0,
        step=0.1,
        help=(
            "In the current prototype this value is derived from dataset acceleration columns. "
            "Live vibration/IMU integration has not yet been implemented."
        ),
    )
    submitted = st.form_submit_button("Predict")

if submitted:
    input_row = pd.DataFrame(
        [
            {
                "speed_km/h": speed,
                "yaw_rate_rad_s": yaw_rate,
                "lean_angle_deg": lean_angle,
                "acceleration_rms_proxy_m_s2": acceleration_rms_proxy,
            }
        ],
        columns=feature_columns,
    )
    prediction = str(model.predict(input_row)[0])

    st.divider()
    if prediction == "safe":
        st.success("SAFE")
    elif prediction == "warning":
        st.warning("WARNING")
    else:
        st.error("UNSAFE")

    st.caption(
        "The output reproduces prototype labels learned from heuristic thresholds. "
        "It is not a certified safety assessment and must not be used to make riding decisions."
    )
