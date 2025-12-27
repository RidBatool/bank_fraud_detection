import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("D:\\ai_projects\\Bank_fraud_detection\\models\\fraud_model.pkl")
scaler = joblib.load("D:\\ai_projects\\Bank_fraud_detection\\models\\scaler.pkl")
feature_names = ["V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
                 "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
                 "V21","V22","V23","V24","V25","V26","V27","V28","Amount"]

st.title("Bank Fraud Detection")

# Input fields for each feature
user_input = []
for feature in feature_names:
    value = st.number_input(f"Enter {feature}", value=0.0)
    user_input.append(value)

if st.button("Predict Fraud"):
    # Convert to array and scale
    X_new = np.array(user_input).reshape(1, -1)
    X_scaled = scaler.transform(X_new)
    
    # Predict
    prob = model.predict_proba(X_scaled)[:,1][0]
    pred = model.predict(X_scaled)[0]
    
    # Show result
    st.write(f"Fraud Probability: {prob*100:.2f}%")
    if prob >= 0.5:
        st.error("⚠️ ALERT: This transaction is FRAUD!")
    else:
        st.success("✅ Transaction seems normal.")
