
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Model Explainability",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Model Explainability")
st.write("Understand which features influence a fraud prediction.")

st.info(
    "This is an educational demonstration using synthetic transaction data. "
    "SHAP explains model behaviour; it does not establish the cause of fraud."
)

# Load existing model
artifact = joblib.load("models/bank_fraud_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]
high_limit = artifact["high_limit"]
feature_columns = artifact["feature_columns"]

# Transaction input
st.subheader("Enter Transaction Details")

with st.form("explainability_form"):

    col1, col2 = st.columns(2)

    with col1:
        step = st.number_input("Transaction Step", min_value=1, value=100)
        amount = st.number_input("Transaction Amount", min_value=0.0, value=5000.0)
        transaction_type = st.selectbox(
            "Transaction Type",
            ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )

    with col2:
        oldbalanceOrg = st.number_input("Sender's Old Balance", min_value=0.0, value=10000.0)
        newbalanceOrig = st.number_input("Sender's New Balance", min_value=0.0, value=5000.0)
        oldbalanceDest = st.number_input("Receiver's Old Balance", min_value=0.0, value=2000.0)
        newbalanceDest = st.number_input("Receiver's New Balance", min_value=0.0, value=7000.0)

    submitted = st.form_submit_button("Explain Prediction")

if submitted:

    # Prepare model input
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

    # Prediction
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    st.metric("Estimated Fraud Score", f"{probability * 100:.2f}%")

    if probability >= threshold:
        st.error("Potentially fraudulent transaction")
    else:
        st.success("Transaction classified as genuine")

    # SHAP explanation
    st.divider()
    st.subheader("Why Did the Model Make This Prediction?")

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(input_data)

        fig, ax = plt.subplots(figsize=(10, 6))

        shap.plots.waterfall(
            shap_values[0],
            max_display=11,
            show=False
        )

        st.pyplot(plt.gcf())
        plt.close()

        st.caption(
            "Features pushing the model output higher or lower are shown "
            "in the explanation. These are model contributions, not causal evidence."
        )

    except Exception as e:
        st.error(f"Unable to generate SHAP explanation: {e}")
