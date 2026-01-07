import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# -----------------------------
# UI Header
# -----------------------------
st.markdown(
    "<h1 style='text-align: center; color: #4CAF50;'>🎓 Student Performance Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Predict whether a student will <b>PASS</b> or <b>FAIL</b></p>",
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Inputs
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("📚 Study Hours per Day", 0.0, 15.0, 5.0, 0.5)
    attendance = st.slider("🏫 Attendance (%)", 0.0, 100.0, 75.0, 1.0)

with col2:
    previous_score = st.slider("📝 Previous Exam Score", 0.0, 100.0, 60.0, 1.0)
    sleep_hours = st.slider("😴 Sleep Hours", 0.0, 12.0, 7.0, 0.5)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Result", use_container_width=True):

    input_df = pd.DataFrame(
        [[study_hours, attendance, previous_score, sleep_hours]],
        columns=["study_hours", "attendance", "previous_score", "sleep_hours"]
    )

    # Prediction
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1] * 100

    # Result
    if prediction[0] == 1:
        st.success(f"✅ **PASS** (Confidence: {probability:.2f}%)")
    else:
        st.error(f"❌ **FAIL** (Confidence: {100 - probability:.2f}%)")

    st.divider()

    # -----------------------------
    # Graph
    # -----------------------------
    st.subheader("📊 Pass Probability Visualization")

    fig, ax = plt.subplots()
    ax.bar(
        ["Fail", "Pass"],
        [100 - probability, probability],
        color=["red", "green"]
    )
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 100)

    st.pyplot(fig)

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    "<hr><p style='text-align:center;'>Made with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)
