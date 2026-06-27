# 🩺 Diabetes Prediction — PIMA Indians Dataset

An end-to-end machine learning project that trains a **Support Vector Machine (SVM)**
classifier to predict whether a patient is diabetic or non-diabetic, based on 8
diagnostic measurements.

---

## 📁 Project Structure

```
diabetes_prediction/
│
├── diabetes_prediction.ipynb   ← Main Jupyter Notebook (full pipeline)
├── README.md                   ← This file
│
├── dataset/
│   └── diabetes.csv            ← PIMA Indians Diabetes Dataset (768 rows)
│
├── model/
│   ├── svm_diabetes_model.pkl  ← Trained SVM classifier (joblib)
│   └── scaler.pkl              ← Fitted StandardScaler (joblib)
│
└── outputs/                    ← All EDA & evaluation plots (PNG, 150 dpi)
    ├── 01_class_distribution.png
    ├── 02_feature_distributions.png
    ├── 03_kde_by_outcome.png
    ├── 04_boxplots.png
    ├── 05_correlation_heatmap.png
    ├── 06_mean_comparison.png
    ├── 07_glucose_vs_bmi.png
    ├── 08_age_distribution.png
    ├── 09_confusion_matrix.png
    └── 10_accuracy_comparison.png
```

---

## 📊 Dataset

| Property        | Details                                |
|-----------------|----------------------------------------|
| Name            | PIMA Indians Diabetes Dataset          |
| Source          | Originally from the National Institute of Diabetes and Digestive and Kidney Diseases |
| Rows            | 768                                    |
| Features        | 8 (all numeric)                        |
| Target          | `Outcome` — 0 (Non-Diabetic), 1 (Diabetic) |
| Class Balance   | 500 Non-Diabetic · 268 Diabetic        |

### Features

| # | Feature                  | Description                                |
|---|--------------------------|--------------------------------------------|
| 1 | Pregnancies              | Number of times pregnant                   |
| 2 | Glucose                  | Plasma glucose concentration (2h OGTT)     |
| 3 | BloodPressure            | Diastolic blood pressure (mm Hg)           |
| 4 | SkinThickness            | Triceps skinfold thickness (mm)            |
| 5 | Insulin                  | 2-hour serum insulin (mu U/ml)             |
| 6 | BMI                      | Body mass index (weight/height²)           |
| 7 | DiabetesPedigreeFunction | Genetic risk function                      |
| 8 | Age                      | Age in years                               |

---

## 🔧 Pipeline

```
Load CSV
   ↓
Data Preprocessing
  · Shape / dtypes / info
  · Missing values & duplicates check
  · Zero-value analysis (physiologically impossible zeros)
  · Descriptive statistics
   ↓
Exploratory Data Analysis (10 visualisations)
   ↓
Define X (features) and y (target)
   ↓
StandardScaler — fit on full dataset, save to disk
   ↓
Train / Test Split — 80/20, stratified
   ↓
SVM Classifier (RBF kernel, C=1.0, gamma='scale')
   ↓
Evaluation
  · Training & Test Accuracy
  · Classification Report (Precision / Recall / F1)
  · Confusion Matrix (absolute + normalised)
   ↓
Predictive System — predict_diabetes()
   ↓
Persist model + scaler (.pkl)
```

---

## 📈 Results

| Metric           | Value     |
|------------------|-----------|
| Training Accuracy| ~78–80%   |
| Test Accuracy    | ~77–79%   |
| Model            | SVM (RBF) |

> Accuracy may vary slightly due to environment differences; all runs use `random_state=42`.

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib notebook
```

### 2. Run the notebook

```bash
jupyter notebook diabetes_prediction.ipynb
```

### 3. Use the predictive system directly

```python
import joblib, numpy as np

model  = joblib.load("model/svm_diabetes_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# [Pregnancies, Glucose, BloodPressure, SkinThickness,
#  Insulin, BMI, DiabetesPedigreeFunction, Age]
patient = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])
result  = model.predict(scaler.transform(patient))
print("Diabetic" if result[0] == 1 else "Non-Diabetic")
```

---

## 🛠️ Tech Stack

| Library       | Version  | Purpose                        |
|---------------|----------|--------------------------------|
| Python        | ≥ 3.8    | Language                       |
| NumPy         | ≥ 1.23   | Array operations               |
| Pandas        | ≥ 1.5    | Data loading & manipulation    |
| Matplotlib    | ≥ 3.6    | Visualisation                  |
| Seaborn       | ≥ 0.12   | Statistical plots              |
| scikit-learn  | ≥ 1.2    | ML pipeline (SVM, scaler, etc.)|
| joblib        | ≥ 1.2    | Model serialisation            |

---
