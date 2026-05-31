># 🏥 Diabetes Prediction System

AI-powered diabetes risk assessment using Machine Learning (Random Forest Classifier)

## 📋 Features

- **Two Portals:**
  - **User Portal**: Simple health inputs (age, height, weight, glucose, blood pressure)
  - **Doctor Portal**: Comprehensive medical data (pregnancies, glucose, BP, skin thickness, insulin, BMI, DPF, age)

- **Machine Learning:**
  - Random Forest Classifier with 100 trees
  - Trained on Pima Indians Diabetes Dataset
  - 80/20 train-test split

- **Modern UI:**
  - Dark theme with professional styling
  - Sidebar navigation
  - Real-time predictions
  - Risk level indicators (Low/Moderate/High)
  - Clinical insights and recommendations

- **Model Persistence:**
  - Pickle-based model serialization
  - Auto-training on first run
  - Fast prediction after initial setup

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Installation

1. **Navigate to project folder:**
   ```bash
   cd "Diabetes Prediction Project"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```

The app will automatically train the model on first run (takes 30-60 seconds), then you'll see the Streamlit interface at `http://localhost:8501`

## 📁 Project Structure

```
Diabetes Prediction Project/
├── app.py                 # Main Streamlit application
├── train_model.py        # Model training script
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── diabetes_model.pkl    # Trained model (auto-generated)
```

## 🔧 File Descriptions

### train_model.py
- Loads Pima Indians Diabetes Dataset
- Trains Random Forest Classifier
- Handles missing values and data preprocessing
- Saves model as `diabetes_model.pkl`
- **Usage:** Automatically called by app on first run, or manually:
  ```bash
  python train_model.py
  ```

### app.py
- Streamlit web application
- Two portals: User Portal and Doctor Portal
- Real-time prediction with probability percentages
- Dark theme UI with custom CSS
- Auto-loads or trains model on startup

### requirements.txt
- streamlit==1.28.0
- scikit-learn==1.3.2
- pandas==2.1.3
- numpy==1.24.3

## 💻 How to Use

### User Portal
1. Select "👤 User Portal" from sidebar
2. Enter basic health metrics:
   - Age
   - Height & Weight (BMI auto-calculated)
   - Blood Pressure
   - Fasting Glucose
   - Family History (Yes/No)
3. Click "🔍 Predict Risk"
4. View risk level and health insights

### Doctor Portal
1. Select "👨‍⚕️ Doctor Portal" from sidebar
2. Enter comprehensive medical data:
   - Pregnancies
   - Glucose level
   - Blood Pressure
   - Skin Thickness
   - Insulin
   - BMI
   - Diabetes Pedigree Function
   - Age
3. Click "🔍 Predict Risk"
4. View clinical prediction and all entered values

## 🎯 Prediction Output

The system displays:
- **🔴 HIGH RISK** (≥60% probability)
- **🟡 MODERATE RISK** (40-60% probability)
- **🟢 LOW RISK** (<40% probability)

Plus the exact probability percentage and relevant health insights.

## 📊 Model Details

- **Algorithm**: Random Forest Classifier
- **Trees**: 100
- **Max Depth**: 15
- **Dataset**: Pima Indians Diabetes (768 samples, 8 features)
- **Train/Test Split**: 80/20
- **Features**:
  1. Pregnancies
  2. Glucose (mg/dL)
  3. Blood Pressure (mm Hg)
  4. Skin Thickness (mm)
  5. Insulin (μU/ml)
  6. BMI (kg/m²)
  7. Diabetes Pedigree Function
  8. Age (years)

## ⚠️ Disclaimer

This system is for **educational purposes only** and should not replace professional medical diagnosis. Always consult with a qualified healthcare provider for medical advice.

## 🔄 Troubleshooting

**Issue**: Model takes long to load on first run
- **Solution**: This is normal. The model trains on first run (~30-60 seconds). Subsequent runs are instant.

**Issue**: Streamlit not found
- **Solution**: Ensure you ran `pip install -r requirements.txt` first

**Issue**: OpenML dataset download fails
- **Solution**: App automatically creates a synthetic dataset as fallback

## 📈 Future Enhancements

Possible improvements:
- Prediction history CSV export
- Model performance metrics dashboard
- Advanced visualization (feature importance, confusion matrix)
- Cross-validation results
- Model explainability (SHAP values)

## 📧 Contact & Support

For issues or suggestions, ensure all dependencies are installed correctly and the Python version is 3.7+.

---

**Created**: 2024
**Model**: Random Forest Classifier
**Dataset**: Pima Indians Diabetes
