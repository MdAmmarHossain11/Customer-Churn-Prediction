
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CustomerInput(BaseModel):
    """
    Input schema for a single customer.
    Field names match the original Telco Customer Churn dataset.
    """

    gender: Literal["Male", "Female"]

    SeniorCitizen: int = Field(ge=0, le=1)

    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]

    tenure: int = Field(ge=0, le=72)

    PhoneService: Literal["Yes", "No"]

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ]

    OnlineSecurity: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    OnlineBackup: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    DeviceProtection: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    TechSupport: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    StreamingTV: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    StreamingMovies: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ]

    PaperlessBilling: Literal["Yes", "No"]

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0, le=200)

    TotalCharges: float = Field(ge=0, le=20000)

    @model_validator(mode="after")
    def validate_service_options(self):
        # Validate phone service options
        if self.PhoneService == "No":
            if self.MultipleLines != "No phone service":
                raise ValueError(
                    "MultipleLines must be 'No phone service' "
                    "when PhoneService is 'No'."
                )

        elif self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines cannot be 'No phone service' "
                "when PhoneService is 'Yes'."
            )

        # Validate internet service options
        internet_features = [
            self.OnlineSecurity,
            self.OnlineBackup,
            self.DeviceProtection,
            self.TechSupport,
            self.StreamingTV,
            self.StreamingMovies
        ]

        if self.InternetService == "No":
            if any(
                feature != "No internet service"
                for feature in internet_features
            ):
                raise ValueError(
                    "All internet-related features must be "
                    "'No internet service' when InternetService is 'No'."
                )

        else:
            if any(
                feature == "No internet service"
                for feature in internet_features
            ):
                raise ValueError(
                    "Internet-related features cannot be "
                    "'No internet service' when internet is available."
                )

        return self


class PredictionResponse(BaseModel):
    """Response schema for a single churn prediction."""

    prediction: int
    prediction_label: str
    churn_probability: float
    risk_level: str
    threshold: float


class BatchPredictionRequest(BaseModel):
    """Request schema for multiple customer predictions."""

    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=100
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""

    total_customers: int
    predictions: list[PredictionResponse]
