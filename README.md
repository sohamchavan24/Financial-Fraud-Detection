# Financial Fraud Detection

An end-to-end machine learning project that identifies potentially fraudulent financial transactions using an XGBoost classifier. The project includes exploratory data analysis, data preprocessing, feature engineering, model evaluation, and an interactive Streamlit application for transaction predictions.

> **Disclaimer:** This project is developed for educational and portfolio purposes. Predictions are model estimates and do not confirm fraudulent activity.

## Features

- Exploratory Data Analysis (EDA) and fraud pattern visualizations
- Data preprocessing and feature engineering
- Comparison of Logistic Regression, Random Forest, and XGBoost
- Fraud classification threshold selection
- Model evaluation using multiple classification metrics
- Interactive four-page Streamlit dashboard
- Transaction prediction with fraud probability
- Transaction history with CSV export

## Repository Structure

```text
Financial-Fraud-Detection/
├── app.py
├── financial_fraud_model.pkl
├── model_metrics.json
├── requirements.txt
├── README.md
├── .gitignore
├── notebooks/
│   └── Financial_Fraud_Detection.ipynb
└── screenshots/
    ├── overview.png
    ├── fraud_detection.PNG
    ├── model_performance.PNG
    └── transaction_history.PNG
```

## Dataset

The project uses a financial transaction dataset containing transaction details such as:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`
- `isFraud`

The original dataset (`transactions.csv`) is not included in this repository because of its size and potential redistribution restrictions.

**Dataset source:** [Add the original dataset source URL here before publishing.]

To run the notebook outside Google Colab, replace the Google Drive mounting section and update the dataset path to your local file location.

## Project Workflow

### 1. Exploratory Data Analysis

- Examined dataset dimensions, data types, missing values, and duplicates.
- Analysed fraud distribution and class imbalance.
- Visualized transaction types, transaction amounts, and fraud patterns.

### 2. Data Preprocessing

Removed unnecessary columns before model development:

`nameOrig`, `nameDest`, `isFlaggedFraud`, `newbalanceOrig`, and `newbalanceDest`.

### 3. Feature Engineering

Created additional features to capture transaction behaviour:

| Feature | Calculation |
|---|---|
| `amount_to_balance_ratio` | `amount / (oldbalanceOrg + 1)` |
| `balance_sufficient` | 1 if `oldbalanceOrg >= amount`, otherwise 0 |
| `amount_to_dest_balance_ratio` | `amount / (oldbalanceDest + 1)` |
| `hour_group` | `step % 24` |

### 4. Model Development

Compared three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

The final saved model uses an XGBoost classifier with:

- Number of estimators: 200
- Maximum depth: 6
- Learning rate: 0.1

A preprocessing pipeline applies one-hot encoding to the categorical transaction type and standard scaling to numerical features.

### 5. Train-Test Split and Threshold Selection

A chronological split was used:

- Training set: `step <= 355`
- Testing set: `step > 355`

The final application uses a classification threshold of **0.70**. Transactions with a predicted fraud probability greater than or equal to this threshold are classified as potentially fraudulent.

## Model Performance

The following metrics were obtained on the held-out test dataset using the 0.70 classification threshold.

| Metric | Result |
|---|---:|
| Accuracy | 99.94% |
| Precision | 91.63% |
| Recall | 91.65% |
| F1-Score | 91.64% |
| ROC-AUC | 99.99% |
| PR-AUC | 98.34% |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 1,244,130 | 356 |
| Actual Fraud | 355 | 3,895 |

The training and testing partitions have different fraud proportions (approximately 0.0775% and 0.3403%, respectively). This distribution difference is an important limitation when interpreting the evaluation results.

## Streamlit Application

The project includes an interactive Streamlit application with four pages:

1. **Overview Dashboard:** Displays transaction statistics, fraud distribution, and model metrics.
2. **Fraud Detection:** Accepts transaction details and predicts fraud probability.
3. **Model Performance:** Displays evaluation metrics and the confusion matrix.
4. **Transaction History:** Displays predicted transactions and provides CSV export.

### Application Screenshots

**Overview Dashboard**

![Overview Dashboard](screenshots/overview.PNG)

**Fraud Detection**

![Fraud Detection](screenshots/fraud_detection.PNG)

**Model Performance**

![Model Performance](screenshots/model_performance.PNG)

**Transaction History**

![Transaction History](screenshots/transaction_history.PNG)

## Installation and Setup

### Prerequisites

- Python 3.11
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Financial-Fraud-Detection.git
cd Financial-Fraud-Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

The trained model and metrics JSON file must be present in the project root directory.

## Limitations

- The model is trained on historical transaction data and may not generalize to all real-world fraud patterns.
- Training and testing partitions have different fraud proportions.
- The selected classification threshold may not be optimal for every application.
- Transaction history is stored in Streamlit session state and is temporary. It is not stored in a persistent database.
- The application does not connect to any real banking or payment network.

## Technologies Used

Python | Pandas | NumPy | Scikit-learn | XGBoost | Matplotlib | Seaborn | Streamlit | Joblib

## Project Status

Completed portfolio project developed for learning and demonstrating machine learning, data analysis, and interactive application development.
