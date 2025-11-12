# fraud_detection_streamlit
Credic card fraud detection_streamlit
import streamlit as st
import pickle
import numpy as np
from PIL import Image

# Load model and scaler
model = pickle.load(open("model_fraud.sav", "rb"))
scaler = pickle.load(open("scaler_fraud.sav", "rb"))

# App title and logo
st.set_page_config(page_title="💳 Fraud Detection System", layout="centered")
st.title("💳 Intelligent Fraud Detection Dashboard")
st.markdown("### Using Machine Learning to Prevent Financial Fraud 🚨")

# Display image
img = Image.open("fraud_image.jpg")
st.image(img, width=500)

# Sidebar section
st.sidebar.header("🔧 System Settings")
show_info = st.sidebar.checkbox("Show Dataset Feature Info", value=True)
show_chart = st.sidebar.checkbox("Show Prediction Confidence Chart", value=True)

# Transaction input section
st.subheader("Enter Transaction Details")
col1, col2 = st.columns(2)

with col1:
    step = st.number_input("Step (Time Interval)", min_value=0.0)
    amount = st.number_input("Transaction Amount ($)", min_value=0.0)
    oldbalanceOrg = st.number_input("Old Balance (Origin)", min_value=0.0)
    newbalanceOrig = st.number_input("New Balance (Origin)", min_value=0.0)
    transaction_type = st.number_input("Transaction Type Code", min_value=0.0)

with col2:
    lat = st.number_input("Customer Latitude", min_value=-90.0, max_value=90.0)
    long = st.number_input("Customer Longitude", min_value=-180.0, max_value=180.0)
    city_pop = st.number_input("City Population", min_value=0.0)
    merch_lat = st.number_input("Merchant Latitude", min_value=-90.0, max_value=90.0)
    merch_long = st.number_input("Merchant Longitude", min_value=-180.0, max_value=180.0)
    hour = st.slider("Transaction Hour (0–23)", 0, 23, 12)
    day = st.slider("Day of Month", 1, 31, 15)
    weekday = st.slider("Weekday (0=Mon, 6=Sun)", 0, 6, 3)

# Input actual label
st.subheader("Enter Actual Transaction Label")
actual_label = st.radio("Select the actual transaction type", ('Non-Fraud', 'Fraud'))
actual_value = 0 if actual_label == 'Non-Fraud' else 1

# Combine all features (21 total, with placeholders for engineered features)
features = np.array([[step, amount, oldbalanceOrg, newbalanceOrig, transaction_type,
                      lat, long, city_pop, merch_lat, merch_long,
                      hour, day, weekday,
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

# Prediction button
if st.button("🔍 Predict Fraud"):
    scaled_features = scaler.transform(features)
    result = model.predict(scaled_features)
    prob = model.predict_proba(scaled_features)[0][1] * 100

    # Show prediction
    if result[0] == 1:
        st.error(f"⚠️ Fraudulent Transaction Detected! (Confidence: {prob:.2f}%)")
    else:
        st.success(f"✅ Safe Transaction (Confidence: {100 - prob:.2f}%)")

    # Confidence bar
    if show_chart:
        st.progress(int(prob) if result[0] == 1 else int(100 - prob))

    # Compare predicted vs actual
    st.markdown("---")
    st.markdown("### 🔎 Prediction vs Actual")
    st.write(f"**Predicted:** {'Fraud' if result[0]==1 else 'Non-Fraud'}")
    st.write(f"**Actual:** {actual_label}")

    # Show if prediction is correct
    if result[0] == actual_value:
        st.success("✅ Prediction matches the actual label")
    else:
        st.error("❌ Prediction does not match the actual label")

# Optional dataset information
if show_info:
    st.markdown("---")
    st.markdown("### 📊 Feature Information")
    st.write("""
    **Step:** Time since the start of dataset recording  
    **Amount:** Transaction amount in USD  
    **Old/New Balance (Origin):** Before and after transaction  
    **Transaction Type Code:** Encoded transaction type (e.g., 1 for CASH_OUT, 2 for PAYMENT)  
    **Latitude/Longitude:** Customer and Merchant coordinates  
    **City Population:** Size of the city where the transaction occurred  
    **Hour, Day, Weekday:** Temporal features for behavior tracking
    """)

st.markdown("---")
st.caption("Developed by Ragendu R | Using Random Forest Classifier")




