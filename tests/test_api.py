"""End-to-end tests through the HTTP layer, using FastAPI's TestClient."""

import pytest
from fastapi.testclient import TestClient

from app.server import app
from churn import config

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "metrics.json").exists(),
    reason="model artifacts missing: run `python -m churn.train`",
)

CUSTOMER = {
    "gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No",
    "tenure": 2, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No", "streaming_tv": "Yes",
    "streaming_movies": "Yes", "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "monthly_charges": 95.5, "total_charges": 191.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # `with` runs the lifespan, so models load
        yield c


def test_health_reports_the_models(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert len(body["models_loaded"]) == 3


def test_model_info_exposes_the_metrics(client):
    body = client.get("/model-info").json()
    assert 0.5 < body["metrics"]["test"]["roc_auc"] <= 1.0
    assert body["top_features"]
    assert body["threshold"] == pytest.approx(
        body["metrics"]["all_models_test"][body["model"]]["threshold"])


def test_predict_returns_a_usable_answer(client):
    body = client.post("/predict", json=CUSTOMER).json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])


def test_an_unknown_category_is_rejected_with_422(client):
    bad = dict(CUSTOMER, contract="Three year")
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_an_out_of_range_tenure_is_rejected(client):
    response = client.post("/predict", json=dict(CUSTOMER, tenure=500))
    assert response.status_code == 422


def test_an_extra_field_is_rejected(client):
    response = client.post("/predict", json=dict(CUSTOMER, salary=1000))
    assert response.status_code == 422


def test_batch_scores_every_customer(client):
    response = client.post("/predict/batch",
                           json={"customers": [CUSTOMER, dict(CUSTOMER, tenure=60,
                                                              contract="Two year")]})
    body = response.json()
    assert body["count"] == 2
    assert body["predictions"][0]["churn_probability"] > body["predictions"][1]["churn_probability"]
