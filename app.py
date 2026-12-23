
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Bank Fraud Detection",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Bank Fraud Detection System")

st.write(
    "Enter transaction details below to check the model's prediction."
)

st.info("This is a demonstration using a synthetic transaction dataset.")

st.subheader("Transaction Details")

with st.form("transaction_form"):

    step = st.number_input(
        "Transaction Step",
        min_value=1,
        value=100
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=5000.0
    )

    transaction_type = st.selectbox(
        "Transaction Type",
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    )

    oldbalanceOrg = st.number_input(
        "Sender's Old Balance",
        min_value=0.0,
        value=10000.0
    )

    newbalanceOrig = st.number_input(
        "Sender's New Balance",
        min_value=0.0,
        value=5000.0
    )

    oldbalanceDest = st.number_input(
        "Receiver's Old Balance",
        min_value=0.0,
        value=2000.0
    )

    newbalanceDest = st.number_input(
        "Receiver's New Balance",
        min_value=0.0,
        value=7000.0
    )

    submitted = st.form_submit_button("Check Transaction")


if submitted:

    artifact = joblib.load("models/bank_fraud_model.pkl")

    model = artifact["model"]
    threshold = artifact["threshold"]
    high_limit = artifact["high_limit"]
    feature_columns = artifact["feature_columns"]

    transaction_data = {
        "step": step,
        "amount": amount,
        "balance_diff_orig": oldbalanceOrg - newbalanceOrig,
        "balance_diff_dest": newbalanceDest - oldbalanceDest,
        "hour": step % 24,
        "type_CASH_IN": int(transaction_type == "CASH_IN"),
        "type_CASH_OUT": int(transaction_type == "CASH_OUT"),
        "type_DEBIT": int(transaction_type == "DEBIT"),
        "type_PAYMENT": int(transaction_type == "PAYMENT"),
        "type_TRANSFER": int(transaction_type == "TRANSFER"),
        "is_high_amount": int(amount > high_limit)
    }

    input_data = pd.DataFrame([transaction_data])
    input_data = input_data[feature_columns]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Fraud Score",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        f"Decision threshold: {threshold * 100:.0f}%"
    )

    if probability >= threshold:
        st.error(
            "⚠️ This transaction is classified as potentially fraudulent."
        )
    else:
        st.success(
            "✅ This transaction is classified as genuine."
        )

    st.caption(
        "Note: This is a model estimate based on synthetic data, "
        "not a guarantee about a real transaction."
    )
