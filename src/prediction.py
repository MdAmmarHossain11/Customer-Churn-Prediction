
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# 1. Load Model and Preprocessor
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "final_churn_model_package.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

model_package = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

model = model_package["model"]
threshold = float(model_package["threshold"])


# --------------------------------------------------
# 2. Feature Configuration
# --------------------------------------------------

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# --------------------------------------------------
# 3. Shared Prediction Result Formatter
# --------------------------------------------------

def format_prediction(probability):
    """Convert a churn probability into prediction details."""

    prediction = int(probability >= threshold)

    if probability < 0.30:
        risk_level = "Low"
    elif probability < 0.60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "prediction": prediction,
        "churn_probability": float(probability),
        "risk_level": risk_level,
        "threshold": threshold
    }


# --------------------------------------------------
# 4. Batch Prediction
# --------------------------------------------------

def predict_churn_batch(customers):
    """
    Predict churn for multiple customers in one batch.

    Args:
        customers: List of customer dictionaries.

    Returns:
        List of prediction dictionaries.
    """

    if not customers:
        raise ValueError("Customer list cannot be empty.")

    # Create a DataFrame containing all customers
    input_df = pd.DataFrame(
        customers,
        columns=FEATURE_COLUMNS
    )

    # Convert numeric columns
    for column in NUMERIC_COLUMNS:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="raise"
        )

    # Apply preprocessing once
    processed_input = preprocessor.transform(input_df)

    # Generate probabilities for the entire batch
    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        processed_input
    )[:, positive_index]

    # Format individual predictions
    results = [
        format_prediction(probability)
        for probability in probabilities
    ]

    return results


# --------------------------------------------------
# 5. Single Customer Prediction
# --------------------------------------------------

def predict_churn(customer_data):
    """Predict churn for a single customer."""

    results = predict_churn_batch([customer_data])

    return results[0]
