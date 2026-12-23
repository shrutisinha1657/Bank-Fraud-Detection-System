
import streamlit as st
import pandas as pd
import joblib

from database.db import create_table, save_transaction

# Page configuration must come first
st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Create database table
create_table()

# Page heading
st.title("🔍 Individual Fraud Detection")

st.write("Enter transaction details to analyse a transaction.")

st.info("This demonstration uses a synthetic transaction dataset.")

# Keep prediction available across reruns
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

# Transaction form
with st.form("transaction_form"):

    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)

    with col1:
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

    with col2:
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

    submitted = st.form_submit_button("Analyse Transaction")


# Generate prediction only after submission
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

    if probability >= threshold:
        prediction = "Potentially Fraudulent"
    else:
        prediction = "Genuine"

    # Save transaction
    save_transaction(
        step,
        amount,
        transaction_type,
        float(probability),
        prediction
    )

    # Store result in session state
    st.session_state.prediction_result = {
        "probability": float(probability),
        "threshold": float(threshold),
        "prediction": prediction
    }

    st.session_state.transaction_saved = True


# Display stored prediction
if st.session_state.prediction_result is not None:

    result = st.session_state.prediction_result

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Estimated Fraud Score",
        f"{result['probability'] * 100:.2f}%"
    )

    st.progress(result["probability"])

    st.caption(
        f"Decision threshold: {result['threshold'] * 100:.0f}%"
    )

    if result["prediction"] == "Potentially Fraudulent":
        st.error("⚠️ Potentially fraudulent transaction")
    else:
        st.success("✅ Transaction classified as genuine")

    if st.session_state.get("transaction_saved", False):
        st.success("Transaction saved successfully in database!")

    st.caption(
        "This is a model estimate based on synthetic data, "
        "not a guarantee about a real transaction."
    )
