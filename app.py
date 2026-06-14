import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Forest Cover Prediction",
    page_icon="🌲",
    layout="wide"
)

# Load Model
model = load_model(
    "models/covtype_ann_model.keras",
    compile=False
)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("🌲 Forest Cover Type Prediction")

st.markdown(
    "Predict forest cover type using environmental features."
)

col1, col2 = st.columns(2)

with col1:

    elevation = st.number_input(
        "Elevation",
        value=2500
    )

    aspect = st.number_input(
        "Aspect",
        value=180
    )

    slope = st.number_input(
        "Slope",
        value=10
    )

    horizontal_hydrology = st.number_input(
        "Horizontal Distance To Hydrology",
        value=100
    )

    vertical_hydrology = st.number_input(
        "Vertical Distance To Hydrology",
        value=20
    )

with col2:

    roadways = st.number_input(
        "Horizontal Distance To Roadways",
        value=500
    )

    hillshade_9am = st.number_input(
        "Hillshade 9am",
        value=220
    )

    hillshade_noon = st.number_input(
        "Hillshade Noon",
        value=230
    )

    hillshade_3pm = st.number_input(
        "Hillshade 3pm",
        value=140
    )

    fire_points = st.number_input(
        "Horizontal Distance To Fire Points",
        value=300
    )

if st.button("Predict Cover Type"):

    sample = np.array([[
        elevation,
        aspect,
        slope,
        horizontal_hydrology,
        vertical_hydrology,
        roadways,
        hillshade_9am,
        hillshade_noon,
        hillshade_3pm,
        fire_points
    ]])

    sample = scaler.transform(sample)

    prediction = model.predict(sample)

    cover_type = np.argmax(prediction) + 1

    st.success(
        f"Predicted Cover Type: {cover_type}"
    )