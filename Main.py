import pandas as pd
import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Sidebar
page = st.sidebar.radio(
    "Select Model Type",
    ["Classification", "Regression"]
)

# ===============================
# CLASSIFICATION
# ===============================
if page == "Classification":
    st.title("EMI Eligibility - Classification")

    @st.cache_resource
    def load_model():
        return joblib.load("model/model.pkl")

    model = load_model()

    age = st.number_input("Age", 18, 100)
    company_type = st.selectbox("Company Type", ["Private", "Government", "Startup"])
    bank_balance = st.number_input("Bank Balance", min_value=0.0)
    college_fees = st.number_input("College Fees", min_value=0.0)

    input_df = pd.DataFrame([{
        "age": age,
        "company_type": company_type,
        "bank_balance": bank_balance,
        "college_fees": college_fees
    }])

    if st.button("Predict Eligibility"):
        probs = model.predict_proba(input_df)[0]
        labels = model.classes_

        st.success(f"Eligibility Result: **{labels[np.argmax(probs)]}**")

        fig, ax = plt.subplots()
        ax.bar(labels, probs * 100)
        ax.set_ylabel("Probability (%)")
        st.pyplot(fig)

# ===============================
# REGRESSION
# ===============================
