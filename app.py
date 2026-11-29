
# CREDIT CARD FRAUD DETECTION SYSTEM
# Using Machine Learning and Streamlit

import streamlit as st
import pandas as pd
import joblib

# Loading saved model and scaler
model = joblib.load('fraud_model.pkl')
scaler = joblib.load('scaler.pkl')
features = joblib.load('feature_columns.pkl')

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Dashboard heading
st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An intelligent system that identifies fraudulent "
    "credit card transactions using Machine Learning."
)

st.divider()

# Upload CSV file
st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    # Reading uploaded dataset
    data = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Transaction Data")
    st.dataframe(data.head())

    # Removing actual target column if present
    X_new = data.drop(columns=['Class'], errors='ignore')

    # Checking required columns
    missing_columns = set(features) - set(X_new.columns)

    if missing_columns:

        st.error(
            f"Missing required columns: {list(missing_columns)}"
        )

    else:

        # Selecting features in correct order
        X_new = X_new[features].copy()

        # Applying previously fitted scaler
        X_new[['Time', 'Amount']] = scaler.transform(
            X_new[['Time', 'Amount']]
        )

        # Predicting transactions
        predictions = model.predict(X_new)

        probabilities = model.predict_proba(X_new)[:, 1]

        # Creating results dataframe
        results = data.copy()

        results['Prediction'] = predictions

        results['Fraud Probability (%)'] = (
            probabilities * 100
        ).round(2)

        results['Status'] = results['Prediction'].map({
            0: 'Genuine Transaction',
            1: 'Fraudulent Transaction'
        })

        # Displaying results
        st.subheader("Prediction Results")

        st.dataframe(results)

        # Calculating transaction statistics
        genuine = (predictions == 0).sum()
        fraud = (predictions == 1).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", len(predictions))
        col2.metric("Genuine Transactions", genuine)
        col3.metric("Fraudulent Transactions", fraud)

        # Download prediction results
        csv = results.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="Download Prediction Results",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

st.divider()

st.caption("Credit Card Fraud Detection | Python | Machine Learning")
