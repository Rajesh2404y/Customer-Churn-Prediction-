# Customer Churn Prediction

Predict whether a telecom customer will leave the service using machine learning.

---

## Problem Statement

Customer churn is one of the biggest challenges in the telecom industry.
This project builds a machine learning model to predict which customers are at risk
of churning, enabling the business to take proactive retention actions.

**Target:** Churn = Yes / No

---

## Dataset

- Source: IBM Telco Customer Churn Dataset
- Rows: 7,043 customers
- Features: 21 columns (demographics, services, billing, contract)
- After cleaning: 7,032 rows, 20 features

Key columns:

| Feature          | Description                        |
|------------------|------------------------------------|
| tenure           | Months the customer has stayed     |
| MonthlyCharges   | Monthly bill amount                |
| TotalCharges     | Total amount charged               |
| Contract         | Month-to-month / One year / Two year |
| InternetService  | DSL / Fiber optic / No             |
| Churn            | Target variable (Yes / No)         |

---

## Project Workflow

```
Business Problem
      |
Dataset Collection
      |
Data Cleaning
      |
Exploratory Data Analysis
      |
Feature Engineering
      |
Encoding
      |
Train/Test Split
      |
Model Training (with SMOTE)
      |
Model Evaluation
      |
Best Model Selection
      |
Deployment (Streamlit)
```

---

## Methodology

### Data Cleaning
- Converted TotalCharges to numeric
- Removed 11 rows with missing values
- Dropped duplicate rows and customerID column

### Feature Engineering
- `AverageSpend` = TotalCharges / tenure
- `TenureGroup` = New (0-12m) / Medium (13-36m) / Loyal (37-72m)

### Encoding
- One-hot encoding via `pd.get_dummies(drop_first=True)`
- Final feature count: 34

### Class Imbalance
- Dataset is imbalanced: 73% No Churn vs 27% Churn
- Applied SMOTE to balance training data

### Models Trained
- Logistic Regression
- Random Forest
- XGBoost

All models use a `sklearn Pipeline` with `StandardScaler`.

---

## Results

| Model               | CV AUC        | Test AUC |
|---------------------|---------------|----------|
| Logistic Regression | 0.9230 +/- 0.0007 | 0.8148 |
| Random Forest       | 0.9157 +/- 0.0022 | 0.8364 |
| XGBoost             | 0.9297 +/- 0.0023 | 0.8278 |

**Best Model: Random Forest (Test AUC = 0.8364)**

### Top 10 Features by Importance
1. tenure
2. PaymentMethod_Electronic check
3. TotalCharges
4. InternetService_Fiber optic
5. PaperlessBilling_Yes
6. Contract_Two year
7. MonthlyCharges
8. AverageSpend
9. TenureGroup_Loyal
10. Contract_One year

---

## Business Insights

- Month-to-month customers churn at **42.7%** vs only **2.8%** for two-year contracts
- Churned customers pay **$74.44/month** on average vs **$61.31** for retained customers
- Fiber optic internet users have higher churn risk
- Electronic check payment method is a strong churn predictor
- New customers (tenure < 12 months) are most at risk

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA
```bash
python data_exploration.py
```

### 3. Train models
```bash
python model_training.py
```

### 4. Launch Streamlit app
```bash
streamlit run app.py
```

---

## Output Files

| File                   | Description                        |
|------------------------|------------------------------------|
| eda_plots.png          | 6-panel EDA visualization          |
| model_evaluation.png   | ROC curves, confusion matrix, AUC  |
| feature_importance.png | Top 10 feature importances         |
| churn_model.pkl        | Saved best model pipeline          |
| feature_columns.pkl    | Feature column names for inference |

---

## Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- matplotlib, seaborn
- Streamlit
- joblib
