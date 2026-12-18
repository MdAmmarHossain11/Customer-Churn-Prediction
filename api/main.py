from io import StringIO
import pandas as pd

from fastapi import FastAPI, UploadFile, File, HTTPException

from src.prediction import (
    predict_churn,
    predict_churn_batch,
    FEATURE_COLUMNS
)

from api.schemas import (
    CustomerInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

from src.prediction import predict_churn, predict_churn_batch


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
    description="Generates predictions for multiple customers in one batch."
)
def predict_batch_customers(request: BatchPredictionRequest):

    customer_data = [
        customer.model_dump()
        for customer in request.customers
    ]

    results = predict_churn_batch(customer_data)

    predictions = []

    for result in results:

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


# --------------------------------------------------
# 5. CSV Batch Prediction
# --------------------------------------------------

@app.post(
    "/predict/csv",
    tags=["Prediction"],
    summary="Predict churn from a CSV file",
    description="""
    Upload a CSV file containing customer records.

    The CSV must contain all 19 required input features.
    The maximum supported file size is 5 MB and the maximum
    number of customer records is 5000.
    """
)
async def predict_from_csv(file: UploadFile = File(...)):

    # Validate file extension
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    # Read file content
    content = await file.read()

    # Limit uploaded file size to 5 MB
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="CSV file exceeds the 5 MB size limit."
        )

    try:
        csv_text = content.decode("utf-8-sig")

        df = pd.read_csv(StringIO(csv_text))

    except (UnicodeDecodeError, pd.errors.ParserError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read the CSV file."
        )

    # Check empty file
    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The CSV file contains no customer records."
        )

    # Check maximum row count
    if len(df) > 5000:
        raise HTTPException(
            status_code=400,
            detail="A maximum of 5000 customer records is allowed."
        )

    # Check required columns
    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "CSV is missing required columns.",
                "missing_columns": missing_columns
            }
        )

    # Ignore extra columns, retaining the model's 19 features
    df = df[FEATURE_COLUMNS]

    # Validate each row using the Pydantic customer schema
    customers = []

    for index, row in df.iterrows():

        try:
            customer = CustomerInput.model_validate(
                row.to_dict()
            )

            customers.append(customer.model_dump())

        except Exception as error:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Invalid customer record in CSV.",
                    "row_number": int(index) + 2,
                    "error": str(error)
                }
            )

    # Run vectorized batch prediction
    try:
        results = predict_churn_batch(customers)

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to process the customer records."
        )

    # Add predictions to the original customer data
    df["prediction"] = [
        result["prediction"]
        for result in results
    ]

    df["prediction_label"] = [
        "Churn" if result["prediction"] == 1 else "Not Churn"
        for result in results
    ]

    df["churn_probability"] = [
        result["churn_probability"]
        for result in results
    ]

    df["risk_level"] = [
        result["risk_level"]
        for result in results
    ]

    return {
        "total_customers": len(df),
        "churn_predictions": int(
            (df["prediction"] == 1).sum()
        ),
        "non_churn_predictions": int(
            (df["prediction"] == 0).sum()
        ),
        "results": df.to_dict(orient="records")
    }
