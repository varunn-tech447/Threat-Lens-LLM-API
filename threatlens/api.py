"""FastAPI application exposing the ThreatLens analysis pipeline.

Endpoints:
    GET  /health     — liveness + model status
    GET  /model-info — classifier details and training metrics
    POST /analyze    — classify a message and explain the result
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .features import extract_indicators
from .llm import explain, llm_configured
from .ml import ThreatClassifier

classifier = ThreatClassifier()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Train on startup if no model file exists yet, so `uvicorn` just works.
    classifier.ensure_loaded()
    yield


app = FastAPI(
    title="ThreatLens API",
    description=(
        "AI-powered email/message threat analysis: TF-IDF + Logistic Regression "
        "classification (spam / phishing / legit), rule-based indicator "
        "extraction, and an LLM explanation layer with an offline fallback."
    ),
    version=__version__,
    lifespan=lifespan,
)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Email or message text to analyse")
    subject: str | None = Field(default=None, description="Optional subject line (prepended to text)")
    sender: str | None = Field(default=None, description="Optional sender address (context only)")


class AnalyzeResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    indicators: dict
    explanation: str
    recommended_action: str
    explanation_source: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "model_loaded": classifier.is_loaded,
        "llm_configured": llm_configured(),
    }


@app.get("/model-info")
def model_info() -> dict:
    info = classifier.model_info()
    info["llm_configured"] = llm_configured()
    info["explanation_mode"] = "llm" if llm_configured() else "fallback (offline templates)"
    return info


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    # Subject lines carry strong signals, so fold them into the analysed text.
    full_text = f"{request.subject}\n{request.text}" if request.subject else request.text

    prediction = classifier.predict(full_text)
    indicators = extract_indicators(full_text)
    explanation = explain(full_text, prediction, indicators)

    return AnalyzeResponse(
        label=prediction.label,
        confidence=round(prediction.confidence, 4),
        probabilities={k: round(v, 4) for k, v in prediction.probabilities.items()},
        indicators=indicators.to_dict(),
        explanation=explanation.explanation,
        recommended_action=explanation.recommended_action,
        explanation_source=explanation.source,
    )
