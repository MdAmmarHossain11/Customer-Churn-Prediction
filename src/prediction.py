import joblib
import pandas as pd

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "final_churn_model_package.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"


# Load model package and preprocessor
model_package = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

model = model_package["model"]
threshold = float(model_package["threshold"])


# Expected input columns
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


def predict_churn(customer_data):

    # Convert input into a DataFrame
    input_df = pd.DataFrame(
        [customer_data],
        columns=FEATURE_COLUMNS
    )

    # Ensure numerical columns have correct types
    numerical_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numerical_columns:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="raise"
        )

    # Apply the original fitted preprocessing pipeline
    processed_input = preprocessor.transform(input_df)

    # Get churn probability
    positive_index = list(model.classes_).index(1)

    churn_probability = model.predict_proba(
        processed_input
    )[0, positive_index]

    # Apply the optimized threshold
    prediction = int(churn_probability >= threshold)

    # Assign illustrative risk categories
    if churn_probability < 0.30:
        risk_level = "Low"
    elif churn_probability < 0.60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "prediction": prediction,
        "churn_probability": float(churn_probability),
        "risk_level": risk_level,
        "threshold": threshold
    }
