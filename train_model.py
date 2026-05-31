"""
Train Diabetes Prediction Model
This script trains a Random Forest classifier on the Pima Indians Diabetes dataset.
The trained model is saved as a pickle file for use in the Streamlit app.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_diabetes_dataset():
    """
    Load and prepare the Pima Indians Diabetes dataset.
    
    Returns:
        X (pd.DataFrame): Features for training
        y (pd.Series): Target variable (diabetes outcome)
    """
    print("Loading Pima Indians Diabetes dataset...")
    
    try:
        # Fetch dataset from OpenML
        diabetes = fetch_openml(data_id=37, as_frame=True, parser='auto')
        data = diabetes.frame.copy()
        
        # Rename columns to standard names
        column_mapping = {
            'preg': 'Pregnancies',
            'plas': 'Glucose',
            'pres': 'BloodPressure',
            'skin': 'SkinThickness',
            'insu': 'Insulin',
            'mass': 'BMI',
            'pedi': 'DiabetesPedigreeFunction',
            'age': 'Age',
            'class': 'Outcome'
        }
        
        # Rename all matching columns
        data = data.rename(columns=column_mapping)
        
        # Convert Outcome to binary (0 or 1)
        data['Outcome'] = (data['Outcome'] == 'tested_positive').astype(int)
        
        # Handle missing values (replace 0 with NaN for certain columns, then fill)
        for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
            data[col] = pd.to_numeric(data[col], errors='coerce')
            data.loc[data[col] == 0, col] = np.nan
        
        # Fill missing values with median
        data = data.fillna(data.median())
        
        # Select features
        feature_cols = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        
        X = data[feature_cols]
        y = data['Outcome']
        
        print(f"Dataset loaded successfully! Shape: {X.shape}")
        return X, y
        
    except Exception as e:
        print(f"Error loading dataset from OpenML: {e}")
        print("Creating synthetic dataset...")
        
        # Create synthetic dataset as fallback
        np.random.seed(42)
        n_samples = 768
        
        X = pd.DataFrame({
            'Pregnancies': np.random.randint(0, 17, n_samples),
            'Glucose': np.random.normal(120, 30, n_samples).clip(50, 200),
            'BloodPressure': np.random.normal(70, 12, n_samples).clip(30, 120),
            'SkinThickness': np.random.normal(20, 10, n_samples).clip(5, 70),
            'Insulin': np.random.normal(100, 50, n_samples).clip(15, 300),
            'BMI': np.random.normal(32, 7, n_samples).clip(15, 60),
            'DiabetesPedigreeFunction': np.random.uniform(0.1, 2.5, n_samples),
            'Age': np.random.randint(21, 81, n_samples)
        })
        
        # Create target based on risk factors
        risk_score = (
            (X['Glucose'] > 125).astype(int) +
            (X['BMI'] > 30).astype(int) +
            (X['BloodPressure'] > 80).astype(int) +
            (X['DiabetesPedigreeFunction'] > 0.6).astype(int)
        )
        y = (risk_score >= 2).astype(int)
        
        print(f"Synthetic dataset created! Shape: {X.shape}")
        return X, y


def train_model(X, y):
    """
    Train Random Forest classifier on the diabetes dataset.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        
    Returns:
        model: Trained Random Forest classifier
    """
    print("\nSplitting dataset into train and test sets...")
    
    # Split data: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    print("\nTraining Random Forest Classifier...")
    
    # Create and train the model
    model = RandomForestClassifier(
        n_estimators=100,      # Number of trees in the forest
        max_depth=15,          # Maximum depth of trees
        min_samples_split=5,   # Minimum samples to split a node
        min_samples_leaf=2,    # Minimum samples in leaf node
        random_state=42,
        n_jobs=-1              # Use all available processors
    )
    
    model.fit(X_train, y_train)
    
    print("Model training complete!")
    
    # Evaluate the model
    print("\nEvaluating model on test set...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    return model


def save_model(model, filepath='diabetes_model.pkl'):
    """
    Save trained model to a pickle file.
    
    Args:
        model: Trained model to save
        filepath (str): Path to save the model
    """
    print(f"\nSaving model to {filepath}...")
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved successfully!")


def main():
    """Main function to execute the training pipeline."""
    print("=" * 60)
    print("DIABETES PREDICTION MODEL TRAINING")
    print("=" * 60)
    
    # Load dataset
    X, y = load_diabetes_dataset()
    
    # Train model
    model = train_model(X, y)
    
    # Save model
    save_model(model)
    
    print("\n" + "=" * 60)
    print("Training pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
