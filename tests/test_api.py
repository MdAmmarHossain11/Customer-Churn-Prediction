
import pytest

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


# --------------------------------------------------
# Sample Valid Customer
# --------------------------------------------------

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 1026.00
}


# --------------------------------------------------
# Test 1: Root Endpoint
# --------------------------------------------------

def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert "Customer Churn Prediction API" in data["message"]


# --------------------------------------------------
# Test 2: Health Endpoint
# --------------------------------------------------

def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


# --------------------------------------------------
# Test 3: Single Customer Prediction
# --------------------------------------------------

def test_single_prediction():

    response = client.post(
        "/predict",
        json=SAMPLE_CUSTOMER
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]

    assert data["prediction_label"] in [
        "Churn",
        "Not Churn"
    ]

    assert 0 <= data["churn_probability"] <= 1

    assert data["risk_level"] in [
        "Low",
        "Medium",
        "High"
    ]

    assert 0 <= data["threshold"] <= 1


# --------------------------------------------------
# Test 4: Batch Prediction
# --------------------------------------------------

def test_batch_prediction():

    second_customer = SAMPLE_CUSTOMER.copy()

    second_customer["tenure"] = 60
    second_customer["Contract"] = "Two year"
    second_customer["PaymentMethod"] = "Mailed check"

    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                SAMPLE_CUSTOMER,
                second_customer
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_customers"] == 2

    assert len(data["predictions"]) == 2

    for prediction in data["predictions"]:

        assert prediction["prediction"] in [0, 1]

        assert 0 <= prediction["churn_probability"] <= 1


# --------------------------------------------------
# Test 5: Invalid SeniorCitizen Value
# --------------------------------------------------

def test_invalid_senior_citizen():

    invalid_customer = SAMPLE_CUSTOMER.copy()

    invalid_customer["SeniorCitizen"] = 5

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


# --------------------------------------------------
# Test 6: Invalid Phone Service Combination
# --------------------------------------------------

def test_invalid_phone_service():

    invalid_customer = SAMPLE_CUSTOMER.copy()

    invalid_customer["PhoneService"] = "No"

    invalid_customer["MultipleLines"] = "No"

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


# --------------------------------------------------
# Test 7: Invalid Internet Service Combination
# --------------------------------------------------

def test_invalid_internet_service():

    invalid_customer = SAMPLE_CUSTOMER.copy()

    invalid_customer["InternetService"] = "No"

    invalid_customer["OnlineSecurity"] = "No"

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


# --------------------------------------------------
# Test 8: Empty Batch Request
# --------------------------------------------------

def test_empty_batch():

    response = client.post(
        "/predict/batch",
        json={"customers": []}
    )

    assert response.status_code == 422


# --------------------------------------------------
# Test 9: Batch Size Limit
# --------------------------------------------------

def test_batch_size_limit():

    customers = [
        SAMPLE_CUSTOMER.copy()
        for _ in range(101)
    ]

    response = client.post(
        "/predict/batch",
        json={"customers": customers}
    )

    assert response.status_code == 422
