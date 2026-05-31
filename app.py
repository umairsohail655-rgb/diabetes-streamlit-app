import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from train_model import train_and_save_model


MODEL_PATH = "diabetes_rf_model.pkl"
HISTORY_CSV = "prediction_history.csv"


def set_dark_theme() -> None:
    """Inject custom CSS so the app uses a dark theme."""
    st.markdown(
        """
        <style>
        .reportview-container, .main, body {
            background-color: #0B0F16;
            color: #E8EAED;
        }
        .stButton>button {
            background-color: #1A73E8;
            color: white;
        }
        .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div>select {
            background: #18222D;
            color: #E8EAED;
        }
        .stMarkdown, .css-1d391kg, .css-1pur7b7 {
            color: #E8EAED;
        }
        .css-ffhzg2 {
            background-color: #0B0F16;
        }
        .stTabs [role="tab"] {
            color: #E8EAED;
        }
        .stTabs [role="tab"]:not(.st-ae) {
            background: #10151F;
        }
        .stTabs [role="tab"].st-ae {
            background: #1A2632;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_model() -> None:
    """Train the model if it does not already exist."""
    if not os.path.exists(MODEL_PATH):
        train_and_save_model(MODEL_PATH)


def load_model():
    """Load the trained Random Forest model from disk."""
    ensure_model()
    return joblib.load(MODEL_PATH)


def ensure_history_csv() -> None:
    """Create the prediction history CSV file with headers if needed."""
    if not os.path.exists(HISTORY_CSV):
        df = pd.DataFrame(
            columns=[
                "Timestamp",
                "Portal",
                "Age",
                "Height_cm",
                "Weight_kg",
                "BMI",
                "BloodPressure",
                "FamilyHistory",
                "Smoking",
                "PhysicalActivity",
                "Pregnancies",
                "Glucose",
                "SkinThickness",
                "Insulin",
                "DiabetesPedigreeFunction",
                "Prediction",
                "Probability",
            ]
        )
        df.to_csv(HISTORY_CSV, index=False)


def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    """Calculate BMI from height in cm and weight in kg."""
    if height_cm <= 0:
        return 0.0
    height_m = height_cm / 100.0
    return weight_kg / (height_m * height_m)


def estimate_user_features(
    age: int,
    blood_pressure: float,
    bmi: float,
    family_history: str,
    smoking: str,
    physical_activity: str,
) -> dict:
    """Estimate doctor-portal features from the user portal inputs."""
    activity_map = {
        "Sedentary": 0,
        "Light": 1,
        "Moderate": 2,
        "Active": 3,
    }
    activity_score = activity_map.get(physical_activity, 1)

    predicted_glucose = max(70, min(180, 100 + (5 if family_history == "Yes" else 0) + (10 if smoking == "Yes" else 0) - 3 * activity_score + (bmi - 25)))
    predicted_skin = max(10, min(55, 18 + 0.4 * bmi))
    predicted_insulin = max(15, min(250, 90 + 2.0 * (bmi - 25) + (10 if smoking == "Yes" else 0) - 8 * activity_score))
    predicted_pregnancies = 1 if family_history == "Yes" else 0
    predicted_pedigree = 1.1 if family_history == "Yes" else 0.35

    return {
        "Pregnancies": float(predicted_pregnancies),
        "Glucose": float(predicted_glucose),
        "BloodPressure": float(blood_pressure),
        "SkinThickness": float(predicted_skin),
        "Insulin": float(predicted_insulin),
        "BMI": float(bmi),
        "DiabetesPedigreeFunction": float(predicted_pedigree),
        "Age": float(age),
    }


def save_prediction(record: dict) -> None:
    """Append a prediction record to the CSV history file."""
    ensure_history_csv()
    df = pd.DataFrame([record])
    df.to_csv(HISTORY_CSV, index=False, mode="a", header=False)


def load_history() -> pd.DataFrame:
    """Load the prediction history from CSV."""
    ensure_history_csv()
    return pd.read_csv(HISTORY_CSV)


def plot_probability_gauge(probability: float) -> None:
    """Render a simple circular gauge style chart for the predicted probability."""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh([0], [probability], color="#1A73E8")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.set_yticks([])
    ax.set_title("Diabetes Risk Probability")
    for spine in ax.spines.values():
        spine.set_visible(False)
    st.pyplot(fig)


def main() -> None:
    st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="wide")
    set_dark_theme()
    st.title("AI Diabetes Prediction System")
    st.markdown(
        "Use the User Portal for lifestyle-based risk estimation and the Doctor Portal for medical-grade predictions."
    )

    model = load_model()
    tabs = st.tabs(["User Portal", "Doctor Portal", "Analytics"])

    with tabs[0]:
        st.subheader("User Portal")
        st.write("Enter your basic vitals and lifestyle details. BMI calculates automatically.")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=10, max_value=100, value=30)
            height = st.number_input("Height (cm)", min_value=100.0, max_value=220.0, value=165.0)
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
            bmi = calculate_bmi(height, weight)
            st.metric("BMI", f"{bmi:.1f}")
            blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=40.0, max_value=200.0, value=80.0)
        with col2:
            family_history = st.selectbox("Family History of Diabetes", ["No", "Yes"])
            smoking = st.selectbox("Smoking", ["No", "Yes"])
            physical_activity = st.selectbox(
                "Physical Activity Level",
                ["Sedentary", "Light", "Moderate", "Active"],
            )
            st.info("The user portal will estimate medical features from your lifestyle inputs.")

        if st.button("Predict Diabetes Risk - User Portal"):
            user_features = estimate_user_features(
                age,
                blood_pressure,
                bmi,
                family_history,
                smoking,
                physical_activity,
            )
            X = pd.DataFrame([user_features])
            probability = float(model.predict_proba(X)[0][1] * 100)
            prediction = "Positive" if probability >= 50 else "Negative"

            st.markdown(f"### Prediction: **{prediction}**")
            st.markdown(f"### Risk probability: **{probability:.1f}%**")
            plot_probability_gauge(probability)

            record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Portal": "User",
                "Age": age,
                "Height_cm": height,
                "Weight_kg": weight,
                "BMI": bmi,
                "BloodPressure": blood_pressure,
                "FamilyHistory": family_history,
                "Smoking": smoking,
                "PhysicalActivity": physical_activity,
                "Pregnancies": user_features["Pregnancies"],
                "Glucose": user_features["Glucose"],
                "SkinThickness": user_features["SkinThickness"],
                "Insulin": user_features["Insulin"],
                "DiabetesPedigreeFunction": user_features["DiabetesPedigreeFunction"],
                "Prediction": prediction,
                "Probability": probability,
            }
            save_prediction(record)
            st.success("Prediction saved to history.")

    with tabs[1]:
        st.subheader("Doctor Portal")
        st.write("Enter clinical values for a precise diabetes risk prediction.")
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
            glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=250.0, value=110.0)
            blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=40.0, max_value=200.0, value=72.0)
            skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0)
        with col2:
            insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=850.0, value=80.0)
            bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=28.0)
            pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
            age = st.number_input("Age", min_value=10, max_value=100, value=30)

        if st.button("Predict Diabetes Risk - Doctor Portal"):
            sample = pd.DataFrame(
                [
                    {
                        "Pregnancies": float(pregnancies),
                        "Glucose": float(glucose),
                        "BloodPressure": float(blood_pressure),
                        "SkinThickness": float(skin_thickness),
                        "Insulin": float(insulin),
                        "BMI": float(bmi),
                        "DiabetesPedigreeFunction": float(pedigree),
                        "Age": float(age),
                    }
                ]
            )
            probability = float(model.predict_proba(sample)[0][1] * 100)
            prediction = "Positive" if probability >= 50 else "Negative"

            st.markdown(f"### Prediction: **{prediction}**")
            st.markdown(f"### Risk probability: **{probability:.1f}%**")
            plot_probability_gauge(probability)

            record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Portal": "Doctor",
                "Age": age,
                "Height_cm": None,
                "Weight_kg": None,
                "BMI": bmi,
                "BloodPressure": blood_pressure,
                "FamilyHistory": None,
                "Smoking": None,
                "PhysicalActivity": None,
                "Pregnancies": float(pregnancies),
                "Glucose": float(glucose),
                "SkinThickness": float(skin_thickness),
                "Insulin": float(insulin),
                "DiabetesPedigreeFunction": float(pedigree),
                "Prediction": prediction,
                "Probability": probability,
            }
            save_prediction(record)
            st.success("Prediction saved to history.")

    with tabs[2]:
        st.subheader("Analytics & History")
        history = load_history()

        if history.empty:
            st.info("No prediction history available yet. Make a prediction to start logging data.")
        else:
            st.markdown("### Prediction history")
            st.dataframe(history.sort_values(by="Timestamp", ascending=False).reset_index(drop=True))

            st.markdown("### Prediction Outcomes")
            counts = history["Prediction"].value_counts()
            fig1, ax1 = plt.subplots(figsize=(5, 4))
            ax1.pie(
                counts,
                labels=counts.index,
                autopct="%1.1f%%",
                colors=["#1A73E8", "#E37400"],
                textprops={"color": "white"},
            )
            ax1.set_title("Prediction Distribution")
            st.pyplot(fig1)

            st.markdown("### Risk Probability Over Time")
            history["Timestamp"] = pd.to_datetime(history["Timestamp"])
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            sns.lineplot(data=history, x="Timestamp", y="Probability", hue="Portal", marker="o", ax=ax2)
            ax2.set_ylabel("Probability (%)")
            ax2.set_xlabel("Time")
            ax2.set_title("Logged Risk Percentage Trend")
            ax2.legend(title="Portal")
            st.pyplot(fig2)

            st.markdown("### Model Feature Importance")
            importance = pd.Series(
                model.feature_importances_,
                index=[
                    "Pregnancies",
                    "Glucose",
                    "BloodPressure",
                    "SkinThickness",
                    "Insulin",
                    "BMI",
                    "DiabetesPedigreeFunction",
                    "Age",
                ],
            ).sort_values(ascending=False)
            fig3, ax3 = plt.subplots(figsize=(8, 4))
            sns.barplot(x=importance.values, y=importance.index, palette="coolwarm", ax=ax3)
            ax3.set_title("Feature Importance from Random Forest")
            st.pyplot(fig3)

            st.markdown("### Summary Metrics")
            avg_prob = history["Probability"].mean()
            positive_rate = (history["Prediction"] == "Positive").mean() * 100
            st.metric("Average risk probability", f"{avg_prob:.1f}%")
            st.metric("Positive prediction rate", f"{positive_rate:.1f}%")


if __name__ == "__main__":
    main()
