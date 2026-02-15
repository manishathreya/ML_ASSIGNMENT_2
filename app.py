import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="ML Assignment 2 - Classification", layout="wide")

st.title("🧠 Machine Learning Classification Dashboard")
st.markdown("Breast Cancer Prediction using Multiple ML Models")

# -----------------------------
# Load Dataset
# -----------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Model Selection
# -----------------------------
st.sidebar.header("⚙ Model Selection")

model_name = st.sidebar.selectbox(
    "Choose a Model",
    (
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost",
    ),
)

# -----------------------------
# Initialize Model
# -----------------------------
if model_name == "Logistic Regression":
    model = LogisticRegression(max_iter=5000)
    X_train_use = X_train_scaled
    X_test_use = X_test_scaled

elif model_name == "Decision Tree":
    model = DecisionTreeClassifier()
    X_train_use = X_train
    X_test_use = X_test

elif model_name == "KNN":
    model = KNeighborsClassifier()
    X_train_use = X_train_scaled
    X_test_use = X_test_scaled

elif model_name == "Naive Bayes":
    model = GaussianNB()
    X_train_use = X_train
    X_test_use = X_test

elif model_name == "Random Forest":
    model = RandomForestClassifier()
    X_train_use = X_train
    X_test_use = X_test

elif model_name == "XGBoost":
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    X_train_use = X_train
    X_test_use = X_test

# -----------------------------
# Train Model
# -----------------------------
model.fit(X_train_use, y_train)

y_pred = model.predict(X_test_use)
y_prob = model.predict_proba(X_test_use)[:, 1]

# -----------------------------
# Evaluation Metrics
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)

st.subheader("📊 Evaluation Metrics")

metrics_df = pd.DataFrame(
    {
        "Metric": [
            "Accuracy",
            "AUC Score",
            "Precision",
            "Recall",
            "F1 Score",
            "MCC Score",
        ],
        "Value": [accuracy, auc, precision, recall, f1, mcc],
    }
)

st.table(metrics_df)

# -----------------------------
# Confusion Matrix
# -----------------------------
st.subheader("🔍 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix - {model_name}")

st.pyplot(fig)

# -----------------------------
# CSV Upload Option (Required)
# -----------------------------
st.subheader("📂 Upload Test Dataset (CSV)")

uploaded_file = st.file_uploader("Upload CSV file for prediction", type=["csv"])

if uploaded_file is not None:
    input_data = pd.read_csv(uploaded_file)
    st.write("Uploaded Data Preview:")
    st.dataframe(input_data.head())

    try:
        if model_name in ["Logistic Regression", "KNN"]:
            input_data_scaled = scaler.transform(input_data)
            predictions = model.predict(input_data_scaled)
        else:
            predictions = model.predict(input_data)

        st.success("Predictions Generated Successfully")
        input_data["Prediction"] = predictions
        st.dataframe(input_data)

    except Exception as e:
        st.error("Error in prediction. Make sure the uploaded file has correct feature columns.")
