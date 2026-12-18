
from fastapi import FastAPI

from api.schemas import (
    CustomerInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

from src.prediction import predict_churn


# --------------------------------------------------
# API Metadata
# --------------------------------------------------

tags_metadata = [
    {
        "name": "General",
        "description": "General API information and health checks."
    },
    {
        "name": "Prediction",
        "description": (
            "Machine learning endpoints for predicting "
            "customer churn."
        )
    }
]

app = FastAPI(
    title="Customer Churn Prediction API",
    description="""
    ## Customer Churn Prediction

    A machine learning REST API built using FastAPI.

    This API uses a trained classification model to predict
    whether a telecom customer is likely to churn.

    ### Features
    - Single customer churn prediction
    - Batch customer churn prediction
    - Churn probability estimation
    - Risk level classification
    - Input validation

    **Model:** Optimized machine learning model from Phase 6.
    """,
    version="1.0.0",
    contact={
        "name": "Customer Churn Prediction Project",
        "url": "https://github.com/MdAmmarHossain11/Customer-Churn-Prediction"
    },
    openapi_tags=tags_metadata
)


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get(
    "/",
    tags=["General"],
    summary="API welcome message",
    description="Returns basic information about the API."
)
def home():
    return {
        "message": "Welcome to the Customer Churn Prediction API!",
        "status": "success",
        "documentation": "/docs"
    }


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get(
    "/health",
    tags=["General"],
    summary="Check API health",
    description="Checks whether the API application is responding."
)
def health_check():
    return {
        "status": "healthy",
        "message": "Customer Churn Prediction API is running."
    }


# --------------------------------------------------
# Single Customer Prediction
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict churn for one customer",
    description="""
    Accepts one customer's information and returns:

    - Binary churn prediction
    - Prediction label
    - Churn probability
    - Risk level
    - Model decision threshold

    All input fields must follow the defined customer schema.
    """,
    responses={
        200: {
            "description": "Customer churn prediction generated successfully."
        },
        422: {
            "description": "Invalid customer information."
        }
    }
)
def predict_single_customer(customer: CustomerInput):

    customer_data = customer.model_dump()

    result = predict_churn(customer_data)

    prediction = int(result["prediction"])

    return PredictionResponse(
        prediction=prediction,
        prediction_label=(
            "Churn" if prediction == 1 else "Not Churn"
        ),
        churn_probability=float(result["churn_probability"]),
        risk_level=result["risk_level"],
        threshold=float(result["threshold"])
    )


# --------------------------------------------------
# Batch Customer Prediction
# --------------------------------------------------

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Predict churn for multiple customers",
    description="""
    Accepts a list of customer records and returns
    individual churn predictions for each customer.

    The request supports between 1 and 100 customers.
    """,
    responses={
        200: {
            "description": "Batch predictions generated successfully."
        },
        422: {
            "description": "Invalid batch request or customer information."
        }
    }
)
def predict_batch_customers(request: BatchPredictionRequest):

    predictions = []

    for customer in request.customers:

        customer_data = customer.model_dump()

        result = predict_churn(customer_data)

        prediction = int(result["prediction"])

        predictions.append(
            PredictionResponse(
                prediction=prediction,
                prediction_label=(
                    "Churn" if prediction == 1 else "Not Churn"
                ),
                churn_probability=float(
                    result["churn_probability"]
                ),
                risk_level=result["risk_level"],
                threshold=float(result["threshold"])
            )
        )

    return BatchPredictionResponse(
        total_customers=len(predictions),
        predictions=predictions
    )
