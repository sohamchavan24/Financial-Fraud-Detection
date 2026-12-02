
import streamlit as st
import pandas as pd
import joblib
import json
from datetime import datetime
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# =====================================================
# 2. LOAD MODEL AND PROJECT FILE PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "financial_fraud_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

THRESHOLD = 0.70

# =====================================================
# 3. SESSION STATE
# =====================================================

if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# =====================================================
# 4. APP TITLE
# =====================================================

st.title("💳 Financial Fraud Detection")

st.caption(
    "Machine Learning Based Transaction Fraud Prediction"
)

st.caption("Powered by XGBoost Classifier")

# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview Dashboard",
        "Fraud Detection",
        "Model Performance",
        "Transaction History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "This application uses an XGBoost machine learning "
    "model to estimate the probability of fraudulent transactions."
)

st.sidebar.write(
    f"Classification Threshold: {THRESHOLD * 100:.0f}%"
)

# =====================================================
# 6. OVERVIEW DASHBOARD
# =====================================================

if page == "Overview Dashboard":

    st.header("📊 Overview Dashboard")

    history = st.session_state.transaction_history

    total_transactions = len(history)

    fraud_count = sum(
        1 for transaction in history
        if transaction["prediction"] == "Potential Fraud"
    )

    legitimate_count = total_transactions - fraud_count

    fraud_rate = (
        (fraud_count / total_transactions) * 100
        if total_transactions > 0 else 0
    )

    # Dashboard Metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        total_transactions
    )

    col2.metric(
        "Potential Fraud",
        fraud_count
    )

    col3.metric(
        "Legitimate Transactions",
        legitimate_count
    )

    col4.metric(
        "Fraud Detection Rate",
        f"{fraud_rate:.2f}%"
    )

    st.divider()

    # Transaction Distribution Chart

    st.subheader("Transaction Distribution")

    if total_transactions > 0:

        chart_data = pd.DataFrame({
            "Category": [
                "Potential Fraud",
                "Legitimate"
            ],
            "Count": [
                fraud_count,
                legitimate_count
            ]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

    else:

        st.info(
            "No transactions available. "
            "Go to Fraud Detection and make predictions."
        )

    st.divider()

    # Recent Transactions

    st.subheader("Recent Transactions")

    if total_transactions > 0:

        recent_transactions = []

        for transaction in reversed(history[-5:]):

            recent_transactions.append({
                "Date & Time": transaction["timestamp"],
                "Type": transaction["transaction_type"],
                "Amount": transaction["amount"],
                "Fraud Probability": (
                    f"{transaction['fraud_probability'] * 100:.2f}%"
                ),
                "Prediction": transaction["prediction"]
            })

        recent_df = pd.DataFrame(recent_transactions)

        st.dataframe(
            recent_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No recent transactions available.")

    st.caption(
        "Fraud Detection Rate represents the percentage of "
        "app predictions classified as potential fraud. "
        "It is not model accuracy or recall."
    )

# =====================================================
# 7. FRAUD DETECTION PAGE
# =====================================================

elif page == "Fraud Detection":

    st.header("🔍 Fraud Detection")

    st.write(
        "Enter transaction details to estimate whether "
        "the transaction is potentially fraudulent."
    )

    st.divider()

    st.subheader("Enter Transaction Details")

    # Transaction Input Form

    with st.form("transaction_form"):

        col1, col2 = st.columns(2)

        with col1:

            step = st.number_input(
                "Transaction Step",
                min_value=1,
                value=100,
                step=1
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                [
                    "CASH_IN",
                    "CASH_OUT",
                    "DEBIT",
                    "PAYMENT",
                    "TRANSFER"
                ]
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=10000.0,
                step=1000.0
            )

        with col2:

            oldbalanceOrg = st.number_input(
                "Original Account Balance",
                min_value=0.0,
                value=10000.0,
                step=1000.0
            )

            oldbalanceDest = st.number_input(
                "Destination Account Balance",
                min_value=0.0,
                value=0.0,
                step=1000.0
            )

        submitted = st.form_submit_button(
            "🔍 Predict Transaction",
            use_container_width=True
        )

    # Prediction Logic

    if submitted:

        # Feature Engineering

        amount_to_balance_ratio = (
            amount / (oldbalanceOrg + 1)
        )

        balance_sufficient = int(
            oldbalanceOrg >= amount
        )

        amount_to_dest_balance_ratio = (
            amount / (oldbalanceDest + 1)
        )

        hour_group = step % 24

        # Prepare Input Data

        input_data = pd.DataFrame([{
            "step": step,
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "oldbalanceDest": oldbalanceDest,
            "amount_to_balance_ratio": amount_to_balance_ratio,
            "balance_sufficient": balance_sufficient,
            "amount_to_dest_balance_ratio": amount_to_dest_balance_ratio,
            "hour_group": hour_group
        }])

        # Get Prediction Probabilities

        probabilities = model.predict_proba(input_data)[0]

        fraud_index = list(model.classes_).index(1)
        legitimate_index = list(model.classes_).index(0)

        fraud_probability = float(
            probabilities[fraud_index]
        )

        legitimate_probability = float(
            probabilities[legitimate_index]
        )

        # Apply Classification Threshold

        if fraud_probability >= THRESHOLD:

            prediction = "Potential Fraud"

        else:

            prediction = "Legitimate Transaction"

        # Store Prediction

        result = {
            "transaction_type": transaction_type,
            "amount": amount,
            "original_balance": oldbalanceOrg,
            "destination_balance": oldbalanceDest,
            "step": step,
            "fraud_probability": fraud_probability,
            "legitimate_probability": legitimate_probability,
            "prediction": prediction,
            "timestamp": datetime.now().strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        }

        st.session_state.last_prediction = result

        st.session_state.transaction_history.append(result)

    # Display Latest Prediction

    if st.session_state.last_prediction is not None:

        result = st.session_state.last_prediction

        st.divider()

        st.subheader("📊 Transaction Analysis")

        if result["prediction"] == "Potential Fraud":

            st.error(
                "⚠️ Potential Fraudulent Transaction"
            )

        else:

            st.success(
                "✅ Legitimate Transaction"
            )

        # Probability Metrics

        col1, col2 = st.columns(2)

        col1.metric(
            "Fraud Probability",
            f"{result['fraud_probability'] * 100:.2f}%"
        )

        col2.metric(
            "Legitimate Probability",
            f"{result['legitimate_probability'] * 100:.2f}%"
        )

        # Probability Bars

        st.subheader("Prediction Probabilities")

        st.caption(
            f"Fraud Probability: "
            f"{result['fraud_probability'] * 100:.2f}%"
        )

        st.progress(
            result["fraud_probability"]
        )

        st.caption(
            f"Legitimate Probability: "
            f"{result['legitimate_probability'] * 100:.2f}%"
        )

        st.progress(
            result["legitimate_probability"]
        )

        st.info(
            f"Classification Threshold: "
            f"{THRESHOLD * 100:.0f}%"
        )

        st.caption(
            "A transaction is classified as potentially fraudulent "
            "when its fraud probability is greater than or equal "
            "to the selected threshold."
        )

        # Transaction Summary

        st.subheader("Transaction Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.write("**Transaction Type**")
            st.write(result["transaction_type"])

            st.write("**Transaction Amount**")
            st.write(f"{result['amount']:,.2f}")

            st.write("**Transaction Step**")
            st.write(result["step"])

        with col2:

            st.write("**Original Account Balance**")
            st.write(f"{result['original_balance']:,.2f}")

            st.write("**Destination Account Balance**")
            st.write(f"{result['destination_balance']:,.2f}")

            st.write("**Model Used**")
            st.write("XGBoost")

        # Engineered Features

        with st.expander("View Engineered Features"):

            engineered_data = {
                "amount_to_balance_ratio":
                    result["amount"] / (
                        result["original_balance"] + 1
                    ),

                "balance_sufficient":
                    int(
                        result["original_balance"] >= result["amount"]
                    ),

                "amount_to_dest_balance_ratio":
                    result["amount"] / (
                        result["destination_balance"] + 1
                    ),

                "hour_group":
                    result["step"] % 24
            }

            st.dataframe(
                pd.DataFrame([engineered_data]),
                use_container_width=True
            )

# =====================================================
# 8. MODEL PERFORMANCE PAGE
# =====================================================

elif page == "Model Performance":

    st.header("📈 Model Performance")

    st.write(
        "Evaluation results of the trained XGBoost model "
        "on the test dataset."
    )

    try:

        with open(
            METRICS_PATH,
            "r"
        ) as file:

            metrics = json.load(file)

        st.info(
            f"Evaluation Threshold: "
            f"{metrics['threshold'] * 100:.0f}%"
        )

        st.divider()

        # Evaluation Metrics

        st.subheader("Evaluation Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

        col5.metric(
            "ROC-AUC",
            f"{metrics['roc_auc'] * 100:.2f}%"
        )

        col6.metric(
            "PR-AUC",
            f"{metrics['pr_auc'] * 100:.2f}%"
        )

        st.divider()

        # Confusion Matrix

        st.subheader("Confusion Matrix")

        cm = metrics["confusion_matrix"]

        confusion_df = pd.DataFrame(
            cm,
            index=[
                "Actual Legitimate",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Legitimate",
                "Predicted Fraud"
            ]
        )

        st.dataframe(
            confusion_df.style.background_gradient(
                cmap="Blues"
            ).format("{:,.0f}"),
            use_container_width=True
        )

        # Prediction Breakdown

        tn, fp = cm[0]
        fn, tp = cm[1]

        st.subheader("Prediction Breakdown")

        col1, col2 = st.columns(2)

        col1.metric(
            "Correct Legitimate Predictions",
            f"{tn:,}"
        )

        col2.metric(
            "Correct Fraud Predictions",
            f"{tp:,}"
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "False Fraud Alerts",
            f"{fp:,}"
        )

        col4.metric(
            "Missed Fraud Cases",
            f"{fn:,}"
        )

        st.divider()

        # Model Information

        st.subheader("Model Information")

        st.write("**Algorithm:** XGBoost Classifier")
        st.write("**Classification Threshold:** 0.70")
        st.write("**Positive Class:** Fraud (1)")
        st.write("**Negative Class:** Legitimate (0)")

        st.caption(
            "Metrics are calculated on the held-out test dataset "
            "at the selected classification threshold. "
            "ROC-AUC and PR-AUC use predicted probabilities."
        )

        st.warning(
            "These are test-set evaluation results. "
            "They do not guarantee the same performance "
            "on new real-world transactions."
        )

    except FileNotFoundError:

        st.error(
            "model_metrics.json was not found. "
            "Please place model_metrics.json in the same folder as app.py."
        )

    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError
    ) as error:

        st.error(
            f"Unable to display model metrics: {error}"
        )

# =====================================================
# 9. TRANSACTION HISTORY PAGE
# =====================================================

elif page == "Transaction History":

    st.header("📜 Transaction History")

    history = st.session_state.transaction_history

    if len(history) > 0:

        st.write(
            f"Total Predictions: **{len(history)}**"
        )

        history_data = []

        for index, transaction in enumerate(
            history,
            start=1
        ):

            history_data.append({
                "No.": index,
                "Date & Time": transaction["timestamp"],
                "Transaction Type": transaction["transaction_type"],
                "Amount": transaction["amount"],
                "Fraud Probability": (
                    f"{transaction['fraud_probability'] * 100:.2f}%"
                ),
                "Prediction": transaction["prediction"]
            })

        history_df = pd.DataFrame(history_data)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Download History

        csv_data = pd.DataFrame(history).to_csv(
            index=False
        )

        st.download_button(
            label="⬇️ Download Transaction History",
            data=csv_data,
            file_name="transaction_history.csv",
            mime="text/csv"
        )

        # Clear History

        if st.button("🗑️ Clear Transaction History"):

            st.session_state.transaction_history = []

            st.session_state.last_prediction = None

            st.rerun()

    else:

        st.info(
            "No transactions yet. Go to Fraud Detection "
            "to make your first prediction."
        )

# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.caption(
    "Financial Fraud Detection | XGBoost Machine Learning Project"
)

st.caption(
    "Note: Predictions are model estimates and do not confirm "
    "actual fraudulent activity."
)
