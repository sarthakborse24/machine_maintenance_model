import streamlit as st
import joblib
import numpy as np

@st.cache_resource
def load_model():
    return joblib.load("maintenance_model.pkl")

st.title("🛠️ AI Predictive Maintenance System")
st.info("Predicts potential machine failure based on sensor data.")

try:
    model = load_model()
except:
    st.error("❌ Model file not found. Please upload maintenance_model.pkl")
    st.stop()

air_temp = st.number_input("Air Temperature (K)", min_value=250.0, max_value=350.0, value=300.0)
process_temp = st.number_input("Process Temperature (K)", min_value=250.0, max_value=350.0, value=310.0)
speed = st.number_input("Rotational Speed (rpm)", min_value=0.0, max_value=5000.0, value=1500.0)
torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=300.0, value=50.0)
tool_wear = st.number_input("Tool Wear (min)", min_value=0.0, max_value=300.0, value=10.0)

if st.button("🔍 Predict"):
    input_data = np.array([[air_temp, process_temp, speed, torque, tool_wear]])
    prediction = model.predict(input_data)

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(input_data)[0][1]
        st.metric("Failure Probability", f"{prob:.2%}")

    if prediction[0] == 1:
        st.error("⚠ Machine Failure Likely! Maintenance Required.")
    else:
        st.success("✅ Machine Operating Normally.")