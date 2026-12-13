"""The FastAPI service.

Start it with:  uvicorn app.server:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from churn import __version__, config
from churn.predict import ChurnPredictor

from .schemas import BatchRequest, BatchResponse, Customer, Health, ModelInfo, Prediction

predictor: ChurnPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models once at startup, not on the first request."""
    global predictor
    predictor = ChurnPredictor()
    yield
    predictor = None


app = FastAPI(
    title="ChurnGuard API",
    description=(
        "Predicts the probability that a telecom customer will churn. "
        "Three models are loaded at once: the response includes the chosen "
        "model's decision and every model's probability, so a disagreement is "
        "visible instead of hidden."
    ),
    version=__version__,
    lifespan=lifespan,
)


def get_predictor() -> ChurnPredictor:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models are still loading")
    return predictor


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "service": "ChurnGuard API",
        "version": __version__,
        "docs": "/docs",
        "endpoints": ["/health", "/model-info", "/predict", "/predict/batch"],
    }


@app.get("/health", response_model=Health, tags=["ops"])
def health() -> Health:
    """Is the service up, and are the models in memory?"""
    p = get_predictor()
    return Health(status="ok", model=p.best_model_name,
                  models_loaded=sorted(p.models), version=__version__)


@app.get("/model-info", response_model=ModelInfo, tags=["ops"])
def model_info() -> ModelInfo:
    """Everything a reviewer would ask about the model, without opening a notebook."""
    p = get_predictor()
    return ModelInfo(
        model=p.best_model_name,
        threshold=float(p.thresholds[p.best_model_name]),
        metrics={
            "test": p.metrics["test"],
            "all_models_test": p.metrics["all_models_test"],
            "cross_validation": p.metrics["cross_validation"],
            "trained_at_utc": p.metrics["trained_at_utc"],
        },
        top_features=p.metrics["top_features"],
        dataset=p.metrics["data"],
        allowed_values=config.ALLOWED_VALUES,
    )


@app.post("/predict", response_model=Prediction, tags=["predict"])
def predict(customer: Customer) -> Prediction:
    """Score one customer."""
    p = get_predictor()
    try:
        return Prediction(**p.predict_one(customer.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(request: BatchRequest) -> BatchResponse:
    """Score up to 500 customers in one call."""
    p = get_predictor()
    predictions = [Prediction(**p.predict_one(c.model_dump())) for c in request.customers]
    return BatchResponse(count=len(predictions), predictions=predictions)
