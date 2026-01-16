# regmodel.py
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("cleaned_data.csv")

# Columns
num_cols = [
    'requested_amount','max_monthly_emi','requested_tenure',
    'monthly_salary','groceries_utilities','bank_balance',
    'current_emi_amount','travel_expenses','existing_loans',
    'emergency_fund','credit_score','other_monthly_expenses',
    'college_fees','monthly_rent','school_fees',
    'years_of_employment','age'
]

cat_cols = ['emi_scenario','house_type','company_type']

# Fill missing values
df[num_cols] = df[num_cols].fillna(0)
df[cat_cols] = df[cat_cols].fillna("Unknown")
df["monthly_salary"] = df["monthly_salary"].replace(0, 1)

# Target
df["emi_risk_score"] = (
    (df["max_monthly_emi"] / df["monthly_salary"]) * 40 +
    (df["current_emi_amount"] / df["monthly_salary"]) * 30 +
    (df["credit_score"] < 650).astype(int) * 20 +
    (df["existing_loans"] > 2).astype(int) * 10
).clip(0, 100)

# Features & Target
X = df[num_cols + cat_cols]
y = df["emi_risk_score"]

# Preprocessor
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=25,
        random_state=42,
        n_jobs=1
    ))
])

# Train
pipeline.fit(X, y)

# Save
joblib.dump(pipeline, "model_regression.pkl")
print("✅ Regression model saved as model_regression.pkl")
