
import streamlit as st
import pandas as pd
from database.db import get_transactions

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dark Navy Blue Theme
st.markdown("""
<style>
    .stApp {
        background-color: #0B1530;
        color: #FFFFFF;
    }

    h1, h2, h3, h4, p, label {
        color: #FFFFFF;
    }

    [data-testid="stMetric"] {
        background-color: #142344;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #294675;
    }

    [data-testid="stMetricLabel"] {
        color: #AFC7EA;
        font-size: 15px;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-size: 32px;
        font-weight: bold;
    }

    [data-testid="stMetricDelta"] {
        color: #60A5FA;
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

    [data-testid="stDataFrame"] {
        border: 1px solid #294675;
        border-radius: 10px;
    }

    hr {
        border-color: #294675;
    }
</style>
""", unsafe_allow_html=True)

# Dashboard Heading
st.title("📊 Bank Fraud Detection Dashboard")

st.markdown("""
### Welcome to your Fraud Monitoring Centre

Monitor saved transactions, review suspicious activity,
and explore fraud detection results.
""")

st.info(
    "This portfolio demonstration uses synthetic transaction data."
)

# Load database records
transactions = get_transactions()

if transactions:

    df = pd.DataFrame([dict(row) for row in transactions])

    total = len(df)

    fraud_count = (
        df["prediction"] == "Potentially Fraudulent"
    ).sum()

    genuine_count = (
        df["prediction"] == "Genuine"
    ).sum()

    fraud_percentage = (fraud_count / total) * 100

    # Transaction Overview
    st.divider()
    st.subheader("Transaction Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", total)
    col2.metric("Genuine Transactions", genuine_count)
    col3.metric("Potential Fraud", fraud_count)
    col4.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

    st.divider()

    # Transaction Analysis
    st.subheader("Transaction Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Genuine vs Potential Fraud**")

        prediction_counts = df["prediction"].value_counts()

        st.bar_chart(
            prediction_counts,
            color="#3B82F6"
        )

    with col2:
        st.write("**Transactions by Type**")

        type_counts = df["transaction_type"].value_counts()

        st.bar_chart(
            type_counts,
            color="#60A5FA"
        )

    st.divider()

    # Fraud Score Analysis
    st.subheader("Fraud Score Analysis")

    score_data = df[["id", "fraud_score"]].copy()

    score_data["fraud_score"] = score_data["fraud_score"] * 100

    st.bar_chart(
        score_data,
        x="id",
        y="fraud_score",
        color="#3B82F6"
    )

    st.caption("Fraud scores are displayed as percentages.")

    st.divider()

    # Recent Transactions
    st.subheader("Recent Transactions")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "No saved transactions yet. "
        "Analyse transactions to populate the dashboard."
    )

st.caption(
    "Dashboard statistics are calculated from transactions saved "
    "in the SQLite database. Batch uploads are not included unless "
    "explicitly saved."
)
