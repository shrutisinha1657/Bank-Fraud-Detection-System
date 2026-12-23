
import streamlit as st
import pandas as pd
import io
from datetime import datetime
from database.db import get_transactions

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(
    page_title="Reports",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Reports and Downloads")
st.write("Generate reports from your saved fraud detection transactions.")

st.info("Reports are based on your synthetic transaction demonstration.")

# Fetch database records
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

    # Summary metrics
    st.subheader("Report Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", total)
    col2.metric("Genuine", genuine_count)
    col3.metric("Potential Fraud", fraud_count)
    col4.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

    st.divider()

    # CSV download
    st.subheader("Download CSV Report")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download CSV Report",
        data=csv,
        file_name="fraud_detection_report.csv",
        mime="text/csv"
    )

    st.divider()

    # PDF generation
    st.subheader("Generate PDF Report")

    if st.button("Generate PDF Report"):

        buffer = io.BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4
        )

        styles = getSampleStyleSheet()
        elements = []

        elements.append(
            Paragraph(
                "Bank Fraud Detection Report",
                styles["Title"]
            )
        )

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
                styles["Normal"]
            )
        )

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph("Transaction Summary", styles["Heading2"])
        )

        summary_data = [
            ["Metric", "Value"],
            ["Total Transactions", str(total)],
            ["Genuine Transactions", str(genuine_count)],
            ["Potential Fraud", str(fraud_count)],
            ["Fraud Percentage", f"{fraud_percentage:.2f}%"]
        ]

        summary_table = Table(summary_data)

        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))

        elements.append(summary_table)
        elements.append(Spacer(1, 20))

        elements.append(
            Paragraph("Recent Transactions", styles["Heading2"])
        )

        report_data = [
            ["ID", "Amount", "Type", "Fraud Score", "Prediction"]
        ]

        for _, row in df.head(15).iterrows():
            report_data.append([
                str(row["id"]),
                f"{row['amount']:.2f}",
                str(row["transaction_type"]),
                f"{row['fraud_score'] * 100:.2f}%",
                str(row["prediction"])
            ])

        report_table = Table(
            report_data,
            repeatRows=1
        )

        report_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))

        elements.append(report_table)

        elements.append(Spacer(1, 20))

        elements.append(
            Paragraph(
                "Note: This report is generated from a synthetic "
                "transaction dataset. Predictions are model estimates "
                "and should not be treated as confirmed fraud.",
                styles["Italic"]
            )
        )

        document.build(elements)

        pdf_data = buffer.getvalue()

        st.success("PDF report generated successfully!")

        st.download_button(
            "📄 Download PDF Report",
            data=pdf_data,
            file_name="bank_fraud_report.pdf",
            mime="application/pdf"
        )

else:
    st.warning("No saved transactions available. Analyse transactions first.")
