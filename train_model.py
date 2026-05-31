import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.datasets import fetch_openml


def load_diabetes_data() -> pd.DataFrame:
    """Load the Pima Indians Diabetes dataset and return a cleaned DataFrame."""
    try:
        diabetes = fetch_openml(data_id=37, as_frame=True)  # Pima Indian diabetes dataset
        data = diabetes.frame.copy()
        data = data.rename(
            columns={
                "preg": "Pregnancies",
                "plas": "Glucose",
                "pres": "BloodPressure",
                "skin": "SkinThickness",
                "insu": "Insulin",
                "mass": "BMI",
                "pedi": "DiabetesPedigreeFunction",
                "age": "Age",
                "class": "Outcome",
            }
        )
        data["Outcome"] = data["Outcome"].astype(int)

        # Replace physiologically impossible zeros with NaN, then impute median values
        for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
            data[column] = data[column].replace(0, np.nan)
        data.fillna(data.median(), inplace=True)
        return data

    except Exception as exc:
        print("Warning: Could not download the diabetes dataset from OpenML.")
        print("Falling back to a synthetic placeholder dataset for model training.")

        rng = np.random.default_rng(42)
        rows = 600
        data = pd.DataFrame(
            {
                "Pregnancies": rng.poisson(2, rows).astype(float),
                "Glucose": rng.normal(120, 30, rows).clip(50, 200),
                "BloodPressure": rng.normal(70, 12, rows).clip(30, 120),
                "SkinThickness": rng.normal(20, 10, rows).clip(5, 70),
                "Insulin": rng.normal(100, 50, rows).clip(15, 300),
                "BMI": rng.normal(32, 7, rows).clip(15, 60),
                "DiabetesPedigreeFunction": rng.normal(0.5, 0.3, rows).clip(0.08, 2.5),
                "Age": rng.normal(33, 11, rows).clip(21, 80),
            }
        )
        risk = (
            (data["Glucose"] > 125).astype(int)
            + (data["BMI"] > 30).astype(int)
            + (data["BloodPressure"] > 80).astype(int)
            + (data["DiabetesPedigreeFunction"] > 0.6).astype(int)
        )
        data["Outcome"] = (risk + rng.random(rows) > 2).astype(int)
        return data


def train_and_save_model(model_path: str = "diabetes_rf_model.pkl") -> None:
    """Train a Random Forest model and save it to disk."""
    data = load_diabetes_data()

    features = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]
    X = data[features]
    y = data["Outcome"]

    # Split data into training and validation sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Model training completed.")
    print(f"Validation accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions, digits=4))

    joblib.dump(model, model_path)
    print(f"Saved trained model to {os.path.abspath(model_path)}")


if __name__ == "__main__":
    train_and_save_model()
