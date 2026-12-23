
import streamlit as st
import pandas as pd
from database.db import get_transactions

# Page configuration
st.set_page_config(
    page_title="Transaction History",
    page_icon="📋",
    layout="wide"
)

# Page styling
st.markdown("""
<style>
    .stApp {
        background-color: #0B1530;
        color: #FFFFFF;
    }

    h1, h2, h3, p, label {
        color: #FFFFFF;
    }

    [data-testid="stMetric"] {
        background-color: #142344;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #294675;
    }

    [data-testid="stMetricLabel"] {
        color: #B8C7E0;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF;
    }

    .stButton button, .stDownloadButton button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        border: none;
    }

    .stButton button:hover, .stDownloadButton button:hover {
        background-color: #3B82F6;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Page heading
st.title("📋 Transaction History")
st.write("Review previously analysed transactions.")

st.info("Transaction records are retrieved from your SQLite database.")

# Fetch saved transactions
transactions = get_transactions()

if transactions:

    df = pd.DataFrame([dict(row) for row in transactions])

    # Filters
    st.subheader("Filter Transactions")

    col1, col2 = st.columns(2)

    with col1:
        prediction_filter = st.selectbox(
            "Prediction Type",
            ["All", "Genuine", "Potentially Fraudulent"]
        )

    with col2:
        search_amount = st.number_input(
            "Minimum Transaction Amount",
            min_value=0.0,
            value=0.0
        )

    filtered_df = df.copy()

    if prediction_filter != "All":
        filtered_df = filtered_df[
            filtered_df["prediction"] == prediction_filter
        ]

    filtered_df = filtered_df[
        filtered_df["amount"] >= search_amount
    ]

    # Summary
    st.divider()
    st.subheader("Transaction Records")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(df))
    col2.metric(
        "Genuine",
        (df["prediction"] == "Genuine").sum()
    )
    col3.metric(
        "Potential Fraud",
        (df["prediction"] == "Potentially Fraudulent").sum()
    )

    # Display table
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # Download CSV
    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Transaction History",
        data=csv,
        file_name="transaction_history.csv",
        mime="text/csv"
    )

else:
    st.info(
        "No transactions have been saved yet. "
        "Analyse a transaction first."
    )
