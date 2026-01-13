import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load feature names (from sklearn dataset)
from sklearn.datasets import load_breast_cancer
feature_names = load_breast_cancer().feature_names

# Page config
st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")

st.title("🩺 Breast Cancer Prediction App")
st.write("This app uses an XGBoost ML model to predict breast cancer.")

st.divider()

# Sidebar inputs
st.sidebar.header("Input Features")

user_input = []

for feature in feature_names:
    value = st.sidebar.number_input(
        label=feature,
        min_value=0.0,
        value=0.0,
        step=0.01
    )
    user_input.append(value)

# Convert to DataFrame
input_df = pd.DataFrame([user_input], columns=feature_names)

st.subheader("Input Data")
st.dataframe(input_df)

# Predict button
if st.button("🔍 Predict"):
    # Scale input
    scaled_input = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
        st.error("⚠️ Malignant (Cancer Detected)")
    else:
        st.success("✅ Benign (No Cancer Detected)")

    st.write("Prediction Probabilities:")
    st.write({
        "Malignant": float(probability[0]),
        "Benign": float(probability[1])
    })

st.divider()
st.caption("Model: XGBoost | Scaler: StandardScaler")
