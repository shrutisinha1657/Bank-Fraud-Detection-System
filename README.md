# Bank Fraud Detection System

An end-to-end Machine Learning project that analyses financial transactions and predicts potentially fraudulent activity using XGBoost.

## Project Overview

This project demonstrates how Machine Learning can be used to identify potentially fraudulent transactions in a synthetic mobile-money transaction dataset.

It combines machine learning, data analysis, explainable AI, database integration and an interactive Streamlit application.

**Note:** This is an educational portfolio project using synthetic data. It is not a production banking fraud prevention system.

## Key Features

- **Fraud Detection:** Predicts the probability of fraud for individual transactions.
- **Interactive Dashboard:** Displays transaction statistics and visualisations.
- **Batch Fraud Detection:** Analyses multiple transactions through CSV uploads.
- **Transaction History:** Stores and displays individual prediction records using SQLite.
- **Model Explainability:** Uses SHAP to explain model predictions.
- **Reports:** Generates downloadable CSV and PDF reports.
- **Model Performance:** Displays evaluation metrics and a confusion matrix.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- SQLite
- SHAP
- Matplotlib and Seaborn
- ReportLab

## Machine Learning

Three machine learning algorithms were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

XGBoost was selected based on its validation performance.

### Test Results

| Metric | Score |
|---|---:|
| Fraud Precision | 95.98% |
| Fraud Recall | 75.57% |
| Fraud F1-Score | 84.56% |
| ROC-AUC | 0.9956 |
| PR-AUC | 0.8593 |

The model was evaluated using a stratified train, validation and test split.

## Dataset

The project uses the PaySim synthetic mobile-money transaction dataset.

The original dataset is not included in this repository because of its large file size.

The dataset contains simulated financial transactions and a fraud classification label.

## Project Structure

```text
Bank_Fraud_Project/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
├── database/
│   └── db.py
│
├── models/
│   └── bank_fraud_model.pkl
│
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Fraud_Detection.py
│   ├── 3_Transaction_History.py
│   ├── 4_Batch_Fraud_Detection.py
│   ├── 5_Model_Explainability.py
│   ├── 6_Reports.py
│   └── 7_Model_Performance.py
│
├── reports/
├── utils/
├── Analysis.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Bank_Fraud_Project
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Important Notes

- The original dataset (`data.csv`) is excluded because of its large size.
- The trained model is included in the repository.
- The SQLite database is created locally when the application uses it.
- The model uses transaction balance information, including post-transaction balances. Therefore, it is a transaction analysis demonstration rather than a pre-transaction fraud prevention system.

## Future Improvements

- Simulated live transaction monitoring.
- Real-time dashboard updates.
- Improved model monitoring.
- Cloud deployment.
- Additional model evaluation and testing