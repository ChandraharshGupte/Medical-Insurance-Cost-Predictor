# Medical Insurance Cost Predictor - Streamlit App
# Designed for beginner ML students (Second-Year Engineering)

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Medical Insurance Cost Predictor",
    page_icon="🏥",
    layout="centered"
)

# --- Custom Premium CSS Styling ---
st.markdown("""
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Header styling */
    .main-title {
        color: #00796b;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }
    .sub-title {
        color: #555555;
        text-align: center;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    
    /* Input section header */
    .section-header {
        color: #00796b;
        font-weight: 600;
        border-bottom: 2px solid #e0f2f1;
        padding-bottom: 8px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    
    /* Prediction output card */
    .prediction-card {
        background-color: #e0f2f1;
        padding: 24px;
        border-radius: 12px;
        border-left: 8px solid #009688;
        box-shadow: 0 4px 15px rgba(0, 150, 136, 0.1);
        margin-top: 25px;
        transition: all 0.3s ease;
    }
    
    .prediction-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #00796b;
        margin-bottom: 6px;
    }
    
    .prediction-value-inr {
        font-size: 2.3rem;
        font-weight: 700;
        color: #004d40;
        margin-bottom: 5px;
    }
    
    .prediction-value-usd {
        font-size: 1.1rem;
        color: #00796b;
        font-weight: 400;
    }
    
    /* Hover effects for cards */
    .prediction-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 150, 136, 0.15);
    }
    
    /* Custom button style */
    div.stButton > button:first-child {
        background-color: #009688;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 12px 24px;
        border-radius: 8px;
        border: none;
        box-shadow: 0 4px 10px rgba(0, 150, 136, 0.2);
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 20px;
    }
    div.stButton > button:first-child:hover {
        background-color: #00796b;
        box-shadow: 0 6px 15px rgba(0, 150, 136, 0.35);
        transform: translateY(-2px);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper functions ---
@st.cache_resource
def load_model_data():
    """Loads the trained model and label encoders from pickle file."""
    model_path = "insurance_model.pkl"
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as file:
        data = pickle.load(file)
    return data

# Load the model
model_data = load_model_data()

# --- Main App Layout ---
st.markdown("<h1 class='main-title'>🏥 Medical Insurance Cost Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Enter medical details below to estimate annual insurance charges instantly.</p>", unsafe_allow_html=True)

if model_data is None:
    st.error("⚠️ Model file **'insurance_model.pkl'** was not found! Please run all cells in `train_model.ipynb` first to train and save the model.")
else:
    model = model_data['model']
    encoders = model_data['encoders']

    st.markdown("<h3 class='section-header'>👤 Demographics & Habits</h3>", unsafe_allow_html=True)
    
    # 2-Column layout for input fields
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider(
            "Age (Years)", 
            min_value=18, 
            max_value=100, 
            value=30, 
            step=1,
            help="Select age of the primary beneficiary"
        )
        
        sex = st.selectbox(
            "Sex", 
            options=["Female", "Male"],
            help="Biological sex of the beneficiary"
        )
        
        bmi = st.number_input(
            "BMI (Body Mass Index)", 
            min_value=10.0, 
            max_value=60.0, 
            value=25.0, 
            step=0.1,
            help="Body Mass Index (Weight in kg / Height in m²). Healthy BMI is 18.5 - 24.9"
        )
        
    with col2:
        children = st.selectbox(
            "Number of Children", 
            options=[0, 1, 2, 3, 4, 5],
            index=0,
            help="Number of dependents covered by the insurance"
        )
        
        smoker = st.selectbox(
            "Smoker Status", 
            options=["No", "Yes"],
            help="Specify if the beneficiary is a regular smoker"
        )
        
        region = st.selectbox(
            "Region (US)", 
            options=["Northeast", "Northwest", "Southeast", "Southwest"],
            help="Residential region of the beneficiary"
        )

    # Convert Inputs using pre-trained label encoders
    # Convert inputs to lowercase to match the formatting used during encoder fitting
    encoded_sex = encoders['sex'].transform([sex.lower()])[0]
    encoded_smoker = encoders['smoker'].transform([smoker.lower()])[0]
    encoded_region = encoders['region'].transform([region.lower()])[0]

    # Submit Button
    if st.button("Predict Insurance Cost"):
        # Features DataFrame for prediction (matching training feature names to avoid warnings)
        features = pd.DataFrame(
            [[age, encoded_sex, bmi, children, encoded_smoker, encoded_region]],
            columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region']
        )
        
        # Predict USD charges
        pred_usd = model.predict(features)[0]
        
        # Prevent predicting negative charges
        pred_usd = max(0.0, pred_usd)
        
        # Convert to Indian Rupees (INR)
        # Using conversion rate: 1 USD = 83 INR (June 2026 approximate rate)
        usd_to_inr_rate = 83.0
        pred_inr = pred_usd * usd_to_inr_rate
        
        # Display Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-title">Estimated Medical Insurance Charges</div>
            <div class="prediction-value-inr">₹ {pred_inr:,.2f} / Year</div>
            <div class="prediction-value-usd">Equivalent to <b>${pred_usd:,.2f} USD</b> <span style="font-size:0.85rem; color:#666;">(at 1 USD = ₹83)</span></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Contextual advice for students to understand ML behaviour
        st.markdown("---")
        st.markdown("### 🔍 Model Insights for Engineering Students")
        if smoker == "Yes":
            st.info("💡 **Observation**: Note how selecting 'Yes' for smoker status significantly spikes the predicted cost. In our Linear Regression model, the 'smoker' coefficient is highly positive, reflecting the high healthcare risks associated with smoking.")
        if bmi >= 30.0:
            st.warning("⚠️ **Observation**: BMI is 30 or higher (considered obese). This numerical feature has a positive coefficient, meaning higher BMIs lead to increased predicted medical expenses.")
        st.write("This prediction is powered by a **Linear Regression model** trained on the `medical_insurance.csv` dataset, achieving an R² score of ~74.0%.")

# --- Footer ---
st.markdown("<br><br><p style='text-align: center; color: #888; font-size: 0.8rem;'>Medical Insurance Cost Prediction System | Built using Python, Scikit-Learn, and Streamlit</p>", unsafe_allow_html=True)
