"""The prediction layer the API sits on.

One class owns loading the saved models and turning an API payload into a
prediction. The API layer stays thin, and this class can be tested without
starting a web server.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from . import config


def risk_band(probability: float) -> str:
    """A label a support agent can act on, next to the raw number."""
    if probability < 0.33:
        return "low"
    if probability < 0.66:
        return "medium"
    return "high"


def payload_to_frame(payload: dict) -> pd.DataFrame:
    """Map one API payload (snake_case) to a one-row frame (dataset columns)."""
    payload = dict(payload)
    total_charges = payload.pop("total_charges", None)

    row = {}
    for api_field, column in config.API_FIELDS.items():
        if api_field == "total_charges":
            continue
        if api_field not in payload:
            raise ValueError(f"missing field: {api_field}")
        row[column] = payload[api_field]

    # TotalCharges is optional: a brand new customer has not been billed yet,
    # so monthly x tenure is the honest estimate for them.
    if total_charges is None:
        total_charges = round(float(row["MonthlyCharges"]) * float(row["tenure"]), 2)
    row["TotalCharges"] = float(total_charges)
    row["SeniorCitizen"] = int(row["SeniorCitizen"])
    row["tenure"] = int(row["tenure"])
    row["MonthlyCharges"] = float(row["MonthlyCharges"])
    row["TotalCharges"] = float(row["TotalCharges"])
    return pd.DataFrame([row])


class ChurnPredictor:
    """Loads the artifacts once and serves predictions from memory."""

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = Path(model_dir or config.MODEL_DIR)
        self.models: dict = {}
        self.metrics: dict = {}
        self.thresholds: dict = {}
        self.load()

    def load(self) -> None:
        metrics_path = self.model_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"{metrics_path} not found. Run `python -m churn.train` first."
            )
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.thresholds = self.metrics["thresholds"]
        for name in self.thresholds:
            self.models[name] = joblib.load(self.model_dir / f"{name}.joblib")
        self.best_model_name = self.metrics["model"]

    @property
    def best_model(self):
        return self.models[self.best_model_name]

    def predict_one(self, payload: dict) -> dict:
        frame = payload_to_frame(payload)
        probabilities = {
            name: float(model.predict_proba(frame)[0, 1])
            for name, model in self.models.items()
        }
        probability = probabilities[self.best_model_name]
        threshold = float(self.thresholds[self.best_model_name])
        return {
            "churn_probability": round(probability, 4),
            "will_churn": probability >= threshold,
            "threshold": round(threshold, 3),
            "risk_band": risk_band(probability),
            "model": self.best_model_name,
            "model_probabilities": {k: round(v, 4) for k, v in probabilities.items()},
            "model_agreement": len({v >= float(self.thresholds[k]) for k, v in probabilities.items()}) == 1,
        }

    def predict_many(self, payloads: list[dict]) -> list[dict]:
        return [self.predict_one(p) for p in payloads]
