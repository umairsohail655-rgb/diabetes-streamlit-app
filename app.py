"""
Diabetes Prediction System - Streamlit Web Application
A modern, user-friendly interface for diabetes risk prediction using Random Forest ML model.
Features: User Portal (simple inputs) and Doctor Portal (detailed medical inputs).
"""

import pickle
import os
import pandas as pd
import streamlit as st
from datetime import datetime
from train_model import load_diabetes_dataset, train_model, save_model


# ===== PAGE CONFIGURATION =====
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CUSTOM CSS FOR MODERN UI =====
st.markdown("""
    <style>
    /* Dark navy blue theme background */
    .main {
        background: linear-gradient(135deg, #001a4d 0%, #003366 100%);
        padding: 20px;
    }
    
    /* Sidebar styling - Navy blue */
    .css-1d391kg {
        background: linear-gradient(180deg, #001a4d 0%, #002244 100%);
        border-right: 2px solid #58a6ff;
    }
    
    /* Main heading H1 */
    h1 {
        background: linear-gradient(135deg, #58a6ff 0%, #79c0ff 50%, #d291ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
        font-size: 2.5em;
        letter-spacing: 1px;
        text-shadow: 0 0 20px rgba(88, 166, 255, 0.2);
        margin-bottom: 10px;
    }
    
    /* Subheadings H2 */
    h2 {
        color: #ffffff;
        font-weight: 700;
        font-size: 1.8em;
        border-bottom: 3px solid #d291ff;
        padding-bottom: 10px;
        letter-spacing: 0.5px;
    }
    
    /* Section headers H3 */
    h3 {
        color: #ffffff;
        font-weight: 600;
        font-size: 1.3em;
        text-shadow: 0 0 10px rgba(255, 255, 255, 0.2);
    }
    
    /* Main text */
    .stMarkdown {
        color: #e6edf3;
        font-size: 1.05em;
        line-height: 1.6;
    }
    
    /* Subheader styling */
    .stSubheader {
        color: #ffffff;
        font-weight: 700;
    }
    
    /* Input fields */
    .stNumberInput > div > div > input,
    .stSelectbox > div > div > div,
    .stTextInput > div > div > input {
        background-color: #001a4d !important;
        color: #000000 !important;
        border: 2px solid #58a6ff !important;
        border-radius: 8px !important;
        font-weight: 500;
        padding: 10px;
    }
    
    .stNumberInput > div > div > input:focus,
    .stSelectbox > div > div > div:focus,
    .stTextInput > div > div > input:focus {
        border-color: #d291ff !important;
        box-shadow: 0 0 15px rgba(210, 145, 255, 0.3) !important;
    }
    
    /* Radio buttons */
    .stRadio > div {
        color: #ffffff;
        font-weight: 600;
    }
    
    /* Buttons - Primary */
    .stButton > button {
        background: linear-gradient(135deg, #58a6ff 0%, #79c0ff 100%);
        color: #000000;
        border-radius: 10px;
        border: 2px solid #58a6ff;
        padding: 12px 30px;
        font-weight: 700;
        font-size: 1.1em;
        transition: all 0.3s ease;
        box-shadow: 0 0 20px rgba(88, 166, 255, 0.3);
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #d291ff 0%, #58a6ff 100%);
        box-shadow: 0 0 30px rgba(210, 145, 255, 0.4);
        transform: translateY(-2px);
    }
    
    /* Metrics - High Risk */
    .metric-high-risk {
        background: linear-gradient(135deg, #3d1f1a 0%, #5c2e2a 100%);
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #f85149;
        border-top: 2px solid #f85149;
    }
    
    /* Metrics - Low Risk */
    .metric-low-risk {
        background: linear-gradient(135deg, #1a3a2a 0%, #2d5a45 100%);
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #3fb950;
        border-top: 2px solid #3fb950;
    }
    
    /* Metrics - Moderate Risk */
    .metric-moderate-risk {
        background: linear-gradient(135deg, #3d2f1a 0%, #5c4a2d 100%);
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #d29922;
        border-top: 2px solid #d29922;
    }
    
    /* Standard Metrics */
    .stMetric {
        background-color: #002244;
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #58a6ff;
        box-shadow: 0 0 15px rgba(88, 166, 255, 0.15);
    }
    
    .stMetric .metric-label {
        color: #ffffff;
        font-weight: 700;
        font-size: 0.95em;
    }
    
    .stMetric .metric-value {
        color: #000000;
        font-size: 2em;
        font-weight: 800;
    }
    
    /* Alert boxes */
    .stAlert {
        border-radius: 10px;
        border-left: 5px solid #58a6ff;
        background-color: rgba(88, 166, 255, 0.1);
        padding: 15px;
        font-weight: 500;
    }
    
    /* Info Alert */
    .stInfo {
        background-color: rgba(88, 166, 255, 0.1) !important;
        border-left: 5px solid #58a6ff !important;
        color: #000000 !important;
    }
    
    /* Success Alert */
    .stSuccess {
        background-color: rgba(63, 185, 80, 0.1) !important;
        border-left: 5px solid #3fb950 !important;
        color: #000000 !important;
    }
    
    /* Result cards */
    .result-card {
        background: linear-gradient(135deg, #002244 0%, #001a4d 100%);
        padding: 30px;
        border-radius: 15px;
        border: 3px solid #58a6ff;
        margin: 20px 0;
        box-shadow: 0 0 30px rgba(88, 166, 255, 0.2);
        transition: all 0.3s ease;
    }
    
    .result-card:hover {
        box-shadow: 0 0 50px rgba(88, 166, 255, 0.3);
        transform: translateY(-5px);
    }
    
    .high-risk {
        border: 3px solid #f85149;
        border-top: 5px solid #f85149;
        background: linear-gradient(135deg, #3d1f1a 0%, #2d1015 100%);
        box-shadow: 0 0 30px rgba(248, 81, 73, 0.2);
    }
    
    .moderate-risk {
        border: 3px solid #d29922;
        border-top: 5px solid #d29922;
        background: linear-gradient(135deg, #3d2f1a 0%, #2d2410 100%);
        box-shadow: 0 0 30px rgba(210, 153, 34, 0.2);
    }
    
    .low-risk {
        border: 3px solid #3fb950;
        border-top: 5px solid #3fb950;
        background: linear-gradient(135deg, #1a3a2a 0%, #102815 100%);
        box-shadow: 0 0 30px rgba(63, 185, 80, 0.2);
    }
    
    /* Separator line */
    hr {
        border-color: #58a6ff;
        border-style: solid;
        opacity: 0.4;
    }
    
    /* Column container */
    .element-container {
        background-color: transparent;
    }
    
    /* Divider */
    .css-12sz3gm {
        border-top: 2px solid #58a6ff;
    }
    
    /* Tab styling */
    .stTabs [role="tab"] {
        color: #ffffff;
        font-weight: 600;
        border-bottom: 2px solid transparent;
    }
    
    .stTabs [role="tab"][aria-selected="true"] {
        border-bottom: 3px solid #d291ff;
        color: #ffffff;
    }
    
    /* Radio buttons styling */
    .stRadio > div > label {
        color: #e6edf3;
        font-weight: 600;
    }
    
    /* Widget labels */
    label {
        color: #e6edf3 !important;
        font-weight: 600 !important;
    }
    </style>
""", unsafe_allow_html=True)


# ===== MODEL MANAGEMENT FUNCTIONS =====
@st.cache_resource
def load_or_train_model():
    """
    Load trained model from pickle file, or train if not exists.
    This function is cached to avoid retraining on every page reload.
    """
    model_path = 'diabetes_model.pkl'
    
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    else:
        # Train model if it doesn't exist
        st.info("🔄 Training model for the first time... This may take a moment.")
        X, y = load_diabetes_dataset()
        model = train_model(X, y)
        save_model(model, model_path)
        st.success("✅ Model trained and saved!")
        return model


# ===== PREDICTION FUNCTIONS =====
def predict_diabetes_risk(model, input_data):
    """
    Predict diabetes risk using the trained model.
    
    Args:
        model: Trained Random Forest model
        input_data (dict): Dictionary containing 8 features
        
    Returns:
        tuple: (prediction, probability, risk_level)
    """
    # Prepare data in correct feature order
    features = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ]
    
    # Create DataFrame with features in correct order
    X = pd.DataFrame([input_data], columns=features)
    
    # Get prediction and probability
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    
    # Determine risk level based on probability of diabetes (class 1)
    diabetes_probability = probability[1] * 100
    
    if diabetes_probability >= 60:
        risk_level = "🔴 HIGH RISK"
        risk_color = "high-risk"
    elif diabetes_probability >= 40:
        risk_level = "🟡 MODERATE RISK"
        risk_color = "moderate-risk"
    else:
        risk_level = "🟢 LOW RISK"
        risk_color = "low-risk"
    
    return prediction, diabetes_probability, risk_level, risk_color


def display_result(risk_level, probability, risk_color):
    """Display prediction result in a nice card format."""
    
    # Determine color and icon based on risk level
    if "HIGH" in risk_level:
        emoji = "🔴"
        color_hex = "#f85149"
        heading_color = "#f85149"
    elif "MODERATE" in risk_level:
        emoji = "🟡"
        color_hex = "#d29922"
        heading_color = "#d29922"
    else:
        emoji = "🟢"
        color_hex = "#3fb950"
        heading_color = "#3fb950"
    
    st.markdown(f"""
        <div class="result-card {risk_color}">
            <h2 style="margin-top: 0; margin-bottom: 15px; color: {heading_color};">
                {emoji} {risk_level}
            </h2>
            <p style="font-size: 16px; margin: 8px 0; color: #000000;">
                <strong>Risk Probability:</strong>
            </p>
            <p style="font-size: 48px; margin: 10px 0; font-weight: 800; color: {color_hex}; text-shadow: 0 0 20px {color_hex}40;">
                {probability:.1f}%
            </p>
            <hr style="border-color: {color_hex}; opacity: 0.5; margin: 15px 0;">
            <p style="font-size: 14px; color: #e6edf3; margin: 5px 0;">
                <strong>Status:</strong> 
                <span style="color: {color_hex}; font-size: 15px;">
                    {'High diabetes risk detected' if 'HIGH' in risk_level else 'Moderate risk - monitor closely' if 'MODERATE' in risk_level else 'Low diabetes risk - maintain healthy lifestyle'}
                </span>
            </p>
        </div>
    """, unsafe_allow_html=True)


# ===== USER PORTAL FUNCTION =====
def user_portal():
    """Simple user-friendly interface with basic health metrics."""
    st.markdown("""
        <div style="text-align: center; margin-bottom: 30px;">
            <h2 style="color: #ffffff; font-size: 2.2em;">👤 USER PORTAL</h2>
            <p style="color: #e6edf3; font-size: 1.1em; font-weight: 600;">
                Quick Assessment - Enter Your Basic Health Information
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style="background: linear-gradient(135deg, #002244 0%, #001a4d 100%); 
                    padding: 20px; border-radius: 10px; border-left: 5px solid #58a6ff; margin-bottom: 20px;">
            <p style="color: #ffffff; font-weight: 600; margin: 0;">
                📋 Enter your basic health information for a quick diabetes risk assessment.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<h3 style='color: #ffffff; margin-top: 10px;'>📊 Physical Measurements</h3>", unsafe_allow_html=True)
        age = st.number_input(
            "Age (years)",
            min_value=1, max_value=120, value=40,
            help="Your current age in years"
        )
        
        height = st.number_input(
            "Height (cm)",
            min_value=100.0, max_value=220.0, value=170.0,
            help="Your height in centimeters"
        )
        
        weight = st.number_input(
            "Weight (kg)",
            min_value=30.0, max_value=300.0, value=70.0,
            help="Your weight in kilograms"
        )
        
        # Calculate BMI automatically
        bmi = weight / ((height / 100) ** 2)
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1a3a2a 0%, #0d2817 100%); 
                        padding: 15px; border-radius: 10px; border: 2px solid #3fb950; margin: 10px 0;">
                <p style="color: #e6edf3; margin: 5px 0; font-size: 0.9em;">📊 BMI (Auto-calculated)</p>
                <p style="color: #e6edf3; margin: 5px 0; font-size: 2em; font-weight: 800;">{bmi:.1f}</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("<h3 style='color: #ffffff; margin-top: 10px;'>💉 Medical Values</h3>", unsafe_allow_html=True)
        blood_pressure = st.number_input(
            "Blood Pressure (Systolic, mm Hg)",
            min_value=40, max_value=200, value=120,
            help="Systolic blood pressure reading"
        )
        
        glucose = st.number_input(
            "Fasting Glucose (mg/dL)",
            min_value=50, max_value=400, value=100,
            help="Fasting blood glucose level"
        )
        
        # Family history
        st.markdown("<p style='color: #ffffff; font-weight: 600; margin-top: 15px;'>👨‍👩‍👧 Family History of Diabetes?</p>", unsafe_allow_html=True)
        family_history = st.radio(
            "Family History",
            ["No", "Yes"],
            horizontal=True,
            label_visibility="collapsed"
        )
    
    # Estimate values for doctor-only fields based on user inputs
    if family_history == "Yes":
        pregnancies = 2
        skin_thickness = 25
        insulin = 120
        dpf = 0.8
    else:
        pregnancies = 1
        skin_thickness = 20
        insulin = 80
        dpf = 0.4
    
    st.markdown("<hr style='border-color: #58a6ff; margin: 20px 0;'>", unsafe_allow_html=True)
    
    if st.button("🔍 PREDICT RISK", key="user_predict", use_container_width=True):
        model = load_or_train_model()
        
        # Prepare input data
        input_data = {
            'Pregnancies': float(pregnancies),
            'Glucose': float(glucose),
            'BloodPressure': float(blood_pressure),
            'SkinThickness': float(skin_thickness),
            'Insulin': float(insulin),
            'BMI': float(bmi),
            'DiabetesPedigreeFunction': float(dpf),
            'Age': float(age)
        }
        
        prediction, probability, risk_level, risk_color = predict_diabetes_risk(model, input_data)
        
        display_result(risk_level, probability, risk_color)
        
        # Additional health insights
        st.markdown("### 💡 Health Insights & Recommendations", unsafe_allow_html=True)
        insights = []
        
        if bmi < 18.5:
            insights.append(("✓", "#3fb950", "Your BMI is in the healthy range (Underweight)"))
        elif bmi < 25:
            insights.append(("✓", "#3fb950", "Your BMI is in the healthy range (Normal weight)"))
        elif bmi < 30:
            insights.append(("⚠️", "#d29922", "Your BMI indicates overweight (25-30) - increase physical activity"))
        else:
            insights.append(("⚠️", "#f85149", "Your BMI indicates obesity (>30) - consult a healthcare provider"))
        
        if glucose < 100:
            insights.append(("✓", "#3fb950", "Your fasting glucose is in the normal range"))
        elif glucose < 126:
            insights.append(("⚠️", "#d29922", "Your fasting glucose is in the prediabetic range (100-126)"))
        else:
            insights.append(("⚠️", "#f85149", "Your fasting glucose is elevated - consult a healthcare provider"))
        
        if blood_pressure < 120:
            insights.append(("✓", "#3fb950", "Your blood pressure is normal"))
        elif blood_pressure < 140:
            insights.append(("⚠️", "#d29922", "Your blood pressure is elevated (120-140) - reduce sodium intake"))
        else:
            insights.append(("⚠️", "#f85149", "Your blood pressure is high (>140) - consult a doctor immediately"))
        
        for emoji, color, text in insights:
            st.markdown(f"""
                <div style="background: linear-gradient(135deg, #002244 0%, #001a4d 100%); 
                            padding: 12px; border-radius: 8px; border-left: 4px solid {color}; margin: 10px 0;">
                    <p style="color: {color}; margin: 0; font-weight: 600;">
                        {emoji} {text}
                    </p>
                </div>
            """, unsafe_allow_html=True)


# ===== DOCTOR PORTAL FUNCTION =====
def doctor_portal():
    """Detailed medical interface for healthcare professionals."""
    st.markdown("""
        <div style="text-align: center; margin-bottom: 30px;">
            <h2 style="color: #d291ff; font-size: 2.2em;">👨‍⚕️ DOCTOR PORTAL</h2>
            <p style="color: #e6edf3; font-size: 1.1em; font-weight: 600;">
                Detailed Clinical Assessment - Full Medical Data Input
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style="background: linear-gradient(135deg, #3d1f1a 0%, #2d1015 100%); 
                    padding: 20px; border-radius: 10px; border-left: 5px solid #f85149; margin-bottom: 20px;">
            <p style="color: #f85149; font-weight: 600; margin: 0;">
                🏥 Enter comprehensive medical measurements for a detailed diabetes risk analysis.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<h3 style='color: #ffffff; margin-top: 10px;'>📋 Metabolic Parameters</h3>", unsafe_allow_html=True)
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0, max_value=20, value=0,
            help="Number of pregnancies"
        )
        
        glucose = st.number_input(
            "Glucose (mg/dL)",
            min_value=40, max_value=400, value=100,
            help="Plasma glucose concentration"
        )
        
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=20, max_value=200, value=70,
            help="Diastolic blood pressure"
        )
        
        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0, max_value=100, value=20,
            help="Triceps skin fold thickness"
        )
    
    with col2:
        st.markdown("<h3 style='color: #ffffff; margin-top: 10px;'>💊 Clinical Measurements</h3>", unsafe_allow_html=True)
        insulin = st.number_input(
            "Insulin (μU/ml)",
            min_value=0, max_value=900, value=80,
            help="2-Hour serum insulin"
        )
        
        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=10.0, max_value=70.0, value=28.0,
            help="Body Mass Index"
        )
        
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0, max_value=3.0, value=0.5, step=0.01,
            help="Diabetes pedigree function (genetic factor)"
        )
        
        age = st.number_input(
            "Age (years)",
            min_value=1, max_value=120, value=30,
            help="Age in years"
        )
    
    st.markdown("<hr style='border-color: #d291ff; margin: 20px 0;'>", unsafe_allow_html=True)
    
    if st.button("🔍 PREDICT RISK", key="doctor_predict", use_container_width=True):
        model = load_or_train_model()
        
        # Prepare input data
        input_data = {
            'Pregnancies': float(pregnancies),
            'Glucose': float(glucose),
            'BloodPressure': float(blood_pressure),
            'SkinThickness': float(skin_thickness),
            'Insulin': float(insulin),
            'BMI': float(bmi),
            'DiabetesPedigreeFunction': float(dpf),
            'Age': float(age)
        }
        
        prediction, probability, risk_level, risk_color = predict_diabetes_risk(model, input_data)
        
        display_result(risk_level, probability, risk_color)
        
        # Clinical details
        st.markdown("### 📊 Clinical Analysis Summary", unsafe_allow_html=True)
        
        details = {
            'Pregnancies': pregnancies,
            'Glucose (mg/dL)': glucose,
            'Blood Pressure (mm Hg)': blood_pressure,
            'Skin Thickness (mm)': skin_thickness,
            'Insulin (μU/ml)': insulin,
            'BMI': f"{bmi:.1f}",
            'Diabetes Pedigree Function': f"{dpf:.3f}",
            'Age': age
        }
        
        col1, col2, col3, col4 = st.columns(4)
        cols = [col1, col2, col3, col4]
        
        for idx, (key, val) in enumerate(details.items()):
            with cols[idx % 4]:
                st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #002244 0%, #001a4d 100%); 
                                padding: 15px; border-radius: 8px; border: 2px solid #58a6ff; text-align: center;">
                        <p style="color: #e6edf3; margin: 5px 0; font-size: 0.85em; font-weight: 600;">{key}</p>
                        <p style="color: #e6edf3; margin: 5px 0; font-size: 1.3em; font-weight: 800;">{val}</p>
                    </div>
                """, unsafe_allow_html=True)
        
        # Risk assessment details
        st.markdown("### ⚕️ Risk Assessment Details", unsafe_allow_html=True)
        
        risk_factors = []
        
        if glucose > 125:
            risk_factors.append(("🔴", "#f85149", f"Elevated Glucose: {glucose} mg/dL (Normal: <100)"))
        elif glucose > 100:
            risk_factors.append(("🟡", "#d29922", f"Prediabetic Range: {glucose} mg/dL (100-125)"))
        else:
            risk_factors.append(("🟢", "#3fb950", f"Normal Glucose: {glucose} mg/dL"))
        
        if bmi > 30:
            risk_factors.append(("🔴", "#f85149", f"Obesity: BMI {bmi:.1f} (>30)"))
        elif bmi > 25:
            risk_factors.append(("🟡", "#d29922", f"Overweight: BMI {bmi:.1f} (25-30)"))
        else:
            risk_factors.append(("🟢", "#3fb950", f"Healthy Weight: BMI {bmi:.1f}"))
        
        if blood_pressure > 140:
            risk_factors.append(("🔴", "#f85149", f"High BP: {blood_pressure} mm Hg (>140)"))
        elif blood_pressure > 120:
            risk_factors.append(("🟡", "#d29922", f"Elevated BP: {blood_pressure} mm Hg (120-140)"))
        else:
            risk_factors.append(("🟢", "#3fb950", f"Normal BP: {blood_pressure} mm Hg"))
        
        if insulin > 200:
            risk_factors.append(("🔴", "#f85149", f"High Insulin: {insulin} μU/ml (>200)"))
        elif insulin > 120:
            risk_factors.append(("🟡", "#d29922", f"Elevated Insulin: {insulin} μU/ml (120-200)"))
        else:
            risk_factors.append(("🟢", "#3fb950", f"Normal Insulin: {insulin} μU/ml"))
        
        for emoji, color, text in risk_factors:
            st.markdown(f"""
                <div style="background: linear-gradient(135deg, #002244 0%, #001a4d 100%); 
                            padding: 12px; border-radius: 8px; border-left: 4px solid {color}; margin: 10px 0;">
                    <p style="color: {color}; margin: 0; font-weight: 600;">
                        {emoji} {text}
                    </p>
                </div>
            """, unsafe_allow_html=True)


# ===== MAIN APP =====
def main():
    """Main application function."""
    
    # Sidebar for navigation
    st.sidebar.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <h1 style="color: #ffffff; font-size: 1.8em; margin: 0;">🏥 DIABETES PREDICTOR</h1>
            <p style="color: #000000; font-size: 0.95em; margin: 5px 0;">AI-Powered Risk Assessment</p>
        </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    # Navigation buttons
    portal = st.sidebar.radio(
        "Select Portal:",
        ["👤 User Portal", "👨‍⚕️ Doctor Portal"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    # About section
    st.sidebar.markdown("""
        <div style="background: linear-gradient(135deg, #002244 0%, #001a4d 100%); 
                    padding: 15px; border-radius: 10px; border-left: 5px solid #58a6ff;">
            <h3 style="color: #ffffff; margin-top: 0; font-size: 1.1em;">ℹ️ About System</h3>
            <p style="color: #e6edf3; font-size: 0.9em; line-height: 1.5; margin: 0;">
                <strong style="color: #ffffff;">🤖 AI-Powered:</strong> Machine learning model for diabetes risk prediction<br>
                <strong style="color: #ffffff;">📊 Model:</strong> Random Forest Classifier<br>
                <strong style="color: #ffffff;">📈 Dataset:</strong> Pima Indians Diabetes<br>
                <strong style="color: #f85149;">⚠️ Disclaimer:</strong> For educational purposes only. Not a substitute for professional medical advice.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Main content
    st.markdown("""
        <div style="text-align: center; margin-bottom: 40px;">
            <h1 style="background: linear-gradient(135deg, #58a6ff 0%, #d291ff 100%); 
                      -webkit-background-clip: text; -webkit-text-fill-color: transparent; 
                      background-clip: text; font-size: 3em; margin: 0;">
                🏥 DIABETES RISK PREDICTION SYSTEM
            </h1>
            <h2 style="color: #ffffff; font-size: 1.3em; margin: 10px 0;">
                AI-Powered Diabetes Risk Assessment Using Machine Learning
            </h2>
            <p style="color: #e6edf3; font-size: 1.05em; font-weight: 600; margin: 20px 0;">
                Select a portal from the sidebar to begin your assessment
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <hr style="border-color: #58a6ff; border-style: solid; margin: 30px 0;">
    """, unsafe_allow_html=True)
    
    if "👤 User Portal" in portal:
        user_portal()
    else:
        doctor_portal()


if __name__ == "__main__":
    main()
