"""Tests for the saved artifacts and the prediction logic.

These need models/ to exist, so run `python -m churn.train` first. The test
says so instead of failing with a stack trace.
"""

import pytest

from churn import config
from churn.predict import ChurnPredictor, payload_to_frame, risk_band

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "metrics.json").exists(),
    reason="model artifacts missing: run `python -m churn.train`",
)

HIGH_RISK = {
    "gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No",
    "tenure": 1, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No", "streaming_tv": "Yes",
    "streaming_movies": "Yes", "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "monthly_charges": 99.0, "total_charges": 99.0,
}

LOW_RISK = {
    "gender": "Male", "senior_citizen": 0, "partner": "Yes", "dependents": "Yes",
    "tenure": 68, "phone_service": "Yes", "multiple_lines": "Yes",
    "internet_service": "DSL", "online_security": "Yes", "online_backup": "Yes",
    "device_protection": "Yes", "tech_support": "Yes", "streaming_tv": "No",
    "streaming_movies": "No", "contract": "Two year", "paperless_billing": "No",
    "payment_method": "Credit card (automatic)", "monthly_charges": 40.0,
    "total_charges": 2720.0,
}


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


def test_all_three_models_load(predictor):
    assert set(predictor.models) == {"logistic_regression", "random_forest", "gradient_boosting"}
    assert predictor.best_model_name in predictor.models


def test_probability_is_a_probability(predictor):
    result = predictor.predict_one(HIGH_RISK)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert len(result["model_probabilities"]) == 3


def test_a_new_month_to_month_customer_scores_higher_than_a_loyal_one(predictor):
    high = predictor.predict_one(HIGH_RISK)["churn_probability"]
    low = predictor.predict_one(LOW_RISK)["churn_probability"]
    assert high > low
    assert high > 0.5 > low


def test_missing_total_charges_is_filled_from_monthly_times_tenure():
    payload = dict(HIGH_RISK)
    payload.pop("total_charges")
    frame = payload_to_frame(payload)
    assert frame.loc[0, "TotalCharges"] == pytest.approx(99.0 * 1)


def test_risk_bands_line_up():
    assert risk_band(0.1) == "low"
    assert risk_band(0.5) == "medium"
    assert risk_band(0.9) == "high"
