
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Batch Fraud Detection",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Batch Fraud Detection")
st.write("Upload a CSV file to analyse multiple transactions at once.")

st.info(
    "This demonstration uses a model trained on synthetic transaction data. "
    "Use a CSV with the required transaction columns."
)

# Load existing model
artifact = joblib.load("models/bank_fraud_model.pkl")
model = artifact["model"]
threshold = artifact["threshold"]
high_limit = artifact["high_limit"]
feature_columns = artifact["feature_columns"]

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

required_columns = [
    "step",
    "amount",
    "type",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        elif df.empty:
            st.warning("The uploaded CSV contains no transactions.")

        else:
            st.subheader("Uploaded Data")
            st.write(f"Total transactions uploaded: {len(df)}")
            st.dataframe(df.head(), use_container_width=True)

            if st.button("Analyse All Transactions"):

                if not set(df["type"].dropna().unique()).issubset(
                    {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
                ):
                    st.error("The CSV contains an unsupported transaction type.")

                elif df[required_columns].isnull().any().any():
                    st.error("Please remove missing values from required columns.")

                else:
                    input_data = pd.DataFrame({
                        "step": df["step"],
                        "amount": df["amount"],
                        "balance_diff_orig": (
                            df["oldbalanceOrg"] - df["newbalanceOrig"]
                        ),
                        "balance_diff_dest": (
                            df["newbalanceDest"] - df["oldbalanceDest"]
                        ),
                        "hour": df["step"] % 24,
                        "type_CASH_IN": (df["type"] == "CASH_IN").astype(int),
                        "type_CASH_OUT": (df["type"] == "CASH_OUT").astype(int),
                        "type_DEBIT": (df["type"] == "DEBIT").astype(int),
                        "type_PAYMENT": (df["type"] == "PAYMENT").astype(int),
                        "type_TRANSFER": (df["type"] == "TRANSFER").astype(int),
                        "is_high_amount": (df["amount"] > high_limit).astype(int)
                    })

                    input_data = input_data[feature_columns]

                    probabilities = model.predict_proba(input_data)[:, 1]

                    results = df.copy()
                    results["fraud_score"] = probabilities * 100
                    results["prediction"] = [
                        "Potentially Fraudulent"
                        if probability >= threshold
                        else "Genuine"
                        for probability in probabilities
                    ]

                    total = len(results)
                    fraud_count = (
                        results["prediction"] == "Potentially Fraudulent"
                    ).sum()
                    genuine_count = total - fraud_count
                    fraud_percentage = (fraud_count / total) * 100

                    st.divider()
                    st.subheader("Batch Analysis Results")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Transactions", total)
                    col2.metric("Genuine", genuine_count)
                    col3.metric("Potential Fraud", fraud_count)
                    col4.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "📥 Download Prediction Results",
                        data=csv,
                        file_name="batch_fraud_results.csv",
                        mime="text/csv"
                    )

    except Exception as e:
        st.error(f"Unable to process this CSV: {e}")
