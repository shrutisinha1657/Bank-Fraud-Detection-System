
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(
    page_title="Model Performance",
    page_icon="📈",
    layout="wide"
)

# Dark Navy Blue Styling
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
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #294675;
    }

    [data-testid="stMetricLabel"] {
        color: #AFC7EA;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-size: 30px;
        font-weight: bold;
    }

    hr {
        border-color: #294675;
    }
</style>
""", unsafe_allow_html=True)

# Page Heading
st.title("📈 Model Performance Analysis")

st.write(
    "Evaluate the performance of the trained fraud detection model "
    "using its held-out test results."
)

st.info(
    "These results come from the synthetic PaySim dataset. "
    "They are not a guarantee of performance on real banking transactions."
)

# Actual Test Metrics
st.subheader("Test Performance Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Precision", "95.98%")
col2.metric("Recall", "75.57%")
col3.metric("F1-Score", "84.56%")

col4, col5 = st.columns(2)

col4.metric("ROC-AUC", "99.56%")
col5.metric("PR-AUC", "85.93%")

st.divider()

# Confusion Matrix
st.subheader("Confusion Matrix")

confusion_matrix = np.array([
    [953122, 39],
    [301, 931]
])

fig, ax = plt.subplots(figsize=(8, 5))

fig.patch.set_facecolor("#0B1530")
ax.set_facecolor("#142344")

heatmap = sns.heatmap(
    confusion_matrix,
    annot=True,
    fmt=",",
    cmap="Blues",
    xticklabels=["Genuine", "Fraud"],
    yticklabels=["Genuine", "Fraud"],
    linewidths=2,
    linecolor="#0B1530",
    cbar=True,
    ax=ax,
    annot_kws={"size": 13, "weight": "bold"}
)

# Readable numbers on both dark and light cells
threshold = confusion_matrix.max() / 2

for text in heatmap.texts:
    value = float(text.get_text().replace(",", ""))
    text.set_color(
        "white" if value > threshold else "#0B1530"
    )

ax.set_xlabel("Predicted Class", color="white", fontsize=12)
ax.set_ylabel("Actual Class", color="white", fontsize=12)

ax.set_title(
    "Test Set Confusion Matrix",
    color="white",
    fontsize=15,
    pad=15
)

ax.tick_params(colors="white")

# Colour bar
colorbar = heatmap.collections[0].colorbar
colorbar.ax.yaxis.set_tick_params(color="white")
plt.setp(colorbar.ax.get_yticklabels(), color="white")

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.divider()

# Metric Explanations
st.subheader("Understanding the Metrics")

st.markdown("""
- **Precision (95.98%):** Of the transactions predicted as fraud,
  approximately 95.98% were actually fraud in the test set.

- **Recall (75.57%):** The model identified approximately 75.57%
  of actual fraudulent transactions in the test set.

- **F1-Score (84.56%):** Combines precision and recall into one score.

- **ROC-AUC (99.56%):** Measures how well the model separates the
  two classes across different thresholds.

- **PR-AUC (85.93%):** Measures the precision-recall trade-off,
  especially useful when fraud cases are rare.
""")

st.divider()

# Model Configuration
st.subheader("Model Configuration")

st.markdown("""
- Selected model: XGBoost
- Number of trees: 200
- Maximum depth: 4
- Learning rate: 0.05
- Decision threshold: 0.50
- Dataset: Synthetic PaySim transactions
""")

st.warning(
    "The model uses transaction balance differences calculated from "
    "post-transaction balances. Therefore, this demonstration should "
    "not be presented as a production-ready real-time pre-transaction "
    "bank fraud screening system."
)
