"""Project 2A, step 8: a small web service (FastAPI) that scores payments.

What it is
----------
FastAPI is a Python library to build web APIs: you write ordinary functions, and it turns them into URLs that other
systems call over HTTP with JSON. Pydantic models describe the JSON expected and returned; FastAPI checks every
request against them (a malformed request gets a clear 422 error instead of a crash) and publishes interactive
documentation at /docs.

Endpoints
---------
- GET  /health : is the service up, which model version is loaded.
- POST /score  : a list of payments (each: TransactionID + a dictionary of fields, as in the cleaned table of step 1)
                 -> for each: fraud probability, action (accept / review / block), expected loss, the 5 main
                 reasons (SHAP, for payments sent to review or blocked), plus a summary (count per action) and the
                 server-side latency.

Which model is loaded
---------------------
Environment variable MODEL_URI, read once at start-up (FastAPI "lifespan"):
- a folder containing scorer_config.json (FraudScorer.save): loaded directly, no MLflow needed (used in tests);
- anything else: an MLflow model, e.g. "models:/fraud-scorer@champion" (registry) or a folder saved by MLflow
  (the Docker image uses data/models/fraud_scorer_mlflow).
Default: data/models/fraud_scorer_mlflow.

Run locally:  uv run uvicorn fincrime.serving.api:app --port 8000   then open http://localhost:8000/docs
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fincrime.serving.scorer import CONFIG_FILE, FraudScorer

DEFAULT_URI = "data/models/fraud_scorer_mlflow"
STATE: dict = {}


class Payment(BaseModel):
    TransactionID: int
    fields: dict[str, float | int | str | None] = Field(
        default_factory=dict, description="Cleaned fields of the payment (missing ones are treated as missing)")


class ScoreRequest(BaseModel):
    payments: list[Payment] = Field(min_length=1, max_length=1000)


class Reason(BaseModel):
    feature: str
    value: float | int | str | None
    contribution: float  # SHAP contribution, in log-odds; > 0 pushes towards fraud


class ScoreResult(BaseModel):
    TransactionID: int
    p_fraud: float
    action: str  # accept / review / block
    expected_loss_if_accepted: float
    reasons: list[Reason]  # filled for review and block only (empty for accepted payments)


class ScoreResponse(BaseModel):
    model: str
    latency_ms: float
    summary: dict[str, int]  # number of payments per action, e.g. {"accept": 2, "review": 1, "block": 0}
    results: list[ScoreResult]


def load_model(uri: str):
    """Returns a function DataFrame -> DataFrame, and a label for /health."""
    if (Path(uri) / CONFIG_FILE).exists():
        scorer = FraudScorer.load(uri)
        return scorer.score, f"local:{Path(uri).name}"  # folder name only: /health must not reveal server paths
    from fincrime.serving import mlflow_model
    from fincrime.serving.integrity import IntegrityError, verify

    if Path(uri).is_dir():
        verify(uri)  # step 20: an MLflow pyfunc folder holds a pickle: check every file before loading it
    elif os.environ.get("MODEL_ALLOW_UNPINNED") != "1":  # models:/..., runs:/...: cannot be checked here
        raise IntegrityError(f"model URI {uri!r} is not a local folder: its files cannot be verified before loading "
                             "(set MODEL_ALLOW_UNPINNED=1 to accept)")
    model = mlflow_model.load(uri)
    return model.predict, f"mlflow:{uri}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    uri = os.environ.get("MODEL_URI", DEFAULT_URI)
    STATE["predict"], STATE["model"] = load_model(uri)
    yield
    STATE.clear()


app = FastAPI(title="Card fraud scorer (project 2A)", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if "predict" in STATE else "no model", "model": STATE.get("model")}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    if "predict" not in STATE:
        raise HTTPException(status_code=503, detail="model not loaded")
    start = time.perf_counter()
    frame = pd.DataFrame([p.fields for p in request.payments])
    out = STATE["predict"](frame)
    results = [
        ScoreResult(TransactionID=p.TransactionID, p_fraud=float(row.p_fraud), action=row.action,
                    expected_loss_if_accepted=float(row.expected_loss_if_accepted), reasons=row.reasons)
        for p, row in zip(request.payments, out.itertuples(index=False), strict=True)
    ]
    summary = {a: sum(r.action == a for r in results) for a in ("accept", "review", "block")}
    return ScoreResponse(model=STATE["model"], latency_ms=round(1000 * (time.perf_counter() - start), 2),
                         summary=summary, results=results)
