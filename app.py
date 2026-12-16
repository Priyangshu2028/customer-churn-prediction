import streamlit as st
import pandas as pd
import joblib
import numpy as np
model = joblib.load('models/random_forest_final.pkl')
scaler = joblib.load('models/scaler.pkl')
feature_names = joblib.load('models/feature_names.pkl')

category_levels = joblib.load('models/category_levels.pkl')

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }

    h1 {
        color: #172554;
        font-weight: 800;
    }

    h2, h3 {
        color: #1E3A8A;
    }

    div.stButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 12px 25px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
    <h1 style='text-align: center;'>
        Customer Churn Analytics
    </h1>
    <p style='text-align: center; color: #64748B;'>
        AI-powered customer retention and churn prediction platform
    </p>
""", unsafe_allow_html=True)

st.divider()

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "76.72%")

with col2:
    st.metric("Churn Recall", "79%")

with col3:
    st.metric("ROC-AUC Score", "0.852")

st.divider()

st.subheader("👤 Customer Profile")

st.caption(
    "Enter customer details below to generate a churn prediction."
)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["Yes", "No"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (Months)", 0, 72, 12)

with col2:
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=50.0
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=600.0
    )
st.divider()

st.subheader("📡 Subscription & Services")

st.caption(
    "Configure the customer's subscribed services and payment details."
)

col3, col4 = st.columns(2)

with col3:
    multiple_lines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )
    online_security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )

with col4:
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    paperless_billing = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
input_data = pd.DataFrame({
    'Gender': [gender],
    'Senior Citizen': [senior_citizen],
    'Partner': [partner],
    'Dependents': [dependents],
    'Tenure Months': [tenure],
    'Phone Service': [phone_service],
    'Multiple Lines': [multiple_lines],
    'Internet Service': [internet_service],
    'Online Security': [online_security],
    'Online Backup': [online_backup],
    'Device Protection': [device_protection],
    'Tech Support': [tech_support],
    'Streaming TV': [streaming_tv],
    'Streaming Movies': [streaming_movies],
    'Contract': [contract],
    'Paperless Billing': [paperless_billing],
    'Payment Method': [payment_method],
    'Monthly Charges': [monthly_charges],
    'Total Charges': [total_charges]
})

input_encoded = input_data.copy()

for col in category_levels:
    input_encoded[col] = pd.Categorical(
        input_encoded[col],
        categories=category_levels[col]
    )

input_encoded = pd.get_dummies(
    input_encoded,
    drop_first=True,
    dtype=int
)

input_encoded = input_encoded.reindex(
    columns=feature_names,
    fill_value=0
)
numerical_cols = [
    'Tenure Months',
    'Monthly Charges',
    'Total Charges'
]

input_encoded[numerical_cols] = scaler.transform(
    input_encoded[numerical_cols]
)
if st.button("Predict Churn"):

    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ High Churn Risk")
            st.write("This customer is predicted to leave.")
        else:
            st.success("✅ Customer Retained")
            st.write("This customer is predicted to stay.")

    with col2:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

st.divider()

st.subheader("About This Project")

st.write("""
This Customer Churn Prediction System uses Machine Learning
to identify customers who are likely to discontinue a service.

**Technology Stack:**
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit

**Model Performance:**
- Accuracy: 76.72%
- Churn Recall: 79%
- ROC-AUC: 0.852
""")

st.caption("Developed as a Machine Learning portfolio project.")