"""The API contract, as Pydantic models.

These do the input validation, so a bad payload is rejected with a 422 that
names the field instead of reaching the model and producing nonsense.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from churn.config import ALLOWED_VALUES

YesNo = Literal["Yes", "No"]
YesNoNoService = Literal["Yes", "No", "No internet service"]
YesNoNoPhone = Literal["Yes", "No", "No phone service"]


class Customer(BaseModel):
    """One telecom customer, in the shape a CRM would send."""

    gender: Literal["Female", "Male"]
    senior_citizen: Literal[0, 1] = Field(description="1 if the customer is a senior citizen")
    partner: YesNo
    dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months as a customer")
    phone_service: YesNo
    multiple_lines: YesNoNoPhone
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: YesNoNoService
    online_backup: YesNoNoService
    device_protection: YesNoNoService
    tech_support: YesNoNoService
    streaming_tv: YesNoNoService
    streaming_movies: YesNoNoService
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    monthly_charges: float = Field(ge=0, le=500, description="Current monthly bill")
    total_charges: Optional[float] = Field(
        default=None, ge=0, description="Lifetime bill. Omit it and the API uses monthly x tenure."
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female", "senior_citizen": 0, "partner": "No",
                "dependents": "No", "tenure": 2, "phone_service": "Yes",
                "multiple_lines": "No", "internet_service": "Fiber optic",
                "online_security": "No", "online_backup": "No",
                "device_protection": "No", "tech_support": "No",
                "streaming_tv": "Yes", "streaming_movies": "Yes",
                "contract": "Month-to-month", "paperless_billing": "Yes",
                "payment_method": "Electronic check",
                "monthly_charges": 95.5, "total_charges": 191.0,
            }
        },
    )


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold: float
    risk_band: Literal["low", "medium", "high"]
    model: str
    model_probabilities: dict[str, float]
    model_agreement: bool


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=500)


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok"]
    model: str
    models_loaded: list[str]
    version: str


class ModelInfo(BaseModel):
    model: str
    threshold: float
    metrics: dict
    top_features: list[dict]
    dataset: dict
    allowed_values: dict[str, list[str]]
