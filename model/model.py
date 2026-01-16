import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("cleaned_data.csv")

FEATURES = ["age", "company_type", "bank_balance", "college_fees"]

X = df[FEATURES]
y = df["emi_eligibility"]

# ✅ MUST be column NAMES (list of strings)
num_features = ["age", "bank_balance", "college_fees"]
cat_features = ["company_type"]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)

# Pipeline
pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        n_jobs=1
    ))
])

# Train
pipe.fit(X, y)

# Save
joblib.dump(pipe, "model/model.pkl")
print("✅ Model saved successfully")
