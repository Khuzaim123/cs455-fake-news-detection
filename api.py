"""
REST API for the CS455 Fake News Detection models (FastAPI).

Endpoints
    GET  /          service info
    GET  /health    health check
    GET  /models    available models, their settings and test-set metrics
    POST /predict   {"text": "...", "model": "bilstm" | "cnn" | "lstm" | "all"}
    GET  /docs      interactive documentation (try the API in the browser)

Run locally:  uvicorn api:app --port 8000
"""
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fakenews_core import load_artifacts, predict_proba_fake

ART_DIR = os.environ.get("FAKENEWS_ARTIFACTS", "artifacts")
MODEL_NAMES = {"cnn": "CNN", "lstm": "LSTM", "bilstm": "BiLSTM"}
MIN_WORDS = 5

CFG, VOCAB, MODELS = load_artifacts(ART_DIR)
BEST = CFG.get("best_model", next(iter(MODELS)))
PREP = CFG["preprocessing"]

# Load the NLTK resources now, so the first request is not slow.
predict_proba_fake(MODELS[BEST], VOCAB, "warm up the pre-processing", CFG["max_len"],
                   PREP["remove_stopwords"], PREP["lemmatize"])

app = FastAPI(
    title="Fake News Detection API",
    version="1.0",
    description=("CS455 Deep Learning project: CNN, LSTM and BiLSTM models trained on the ISOT "
                 "Fake News Dataset. Predictions reflect patterns learned from 2016-2017 news "
                 "and are not an independent source of truth."),
)


class PredictRequest(BaseModel):
    text: str = Field(..., description="News headline and/or article body",
                      examples=["The Federal Reserve kept interest rates unchanged on Wednesday, "
                                "saying the labour market remained strong."])
    model: Literal["bilstm", "cnn", "lstm", "all"] = Field(
        "bilstm", description="Which model to use; 'all' returns every model")


class ModelPrediction(BaseModel):
    model: str
    prediction: Literal["REAL", "FAKE"]
    probability_fake: float
    confidence: float


class PredictResponse(BaseModel):
    predictions: list[ModelPrediction]
    words: int


def _predict(key: str, text: str) -> ModelPrediction:
    p = predict_proba_fake(MODELS[key], VOCAB, text, CFG["max_len"],
                           PREP["remove_stopwords"], PREP["lemmatize"])
    return ModelPrediction(model=MODEL_NAMES[key], prediction="FAKE" if p >= 0.5 else "REAL",
                           probability_fake=round(p, 4), confidence=round(max(p, 1 - p), 4))


@app.get("/")
def root():
    return {"service": "Fake News Detection API", "models": list(MODELS), "best_model": BEST,
            "docs": "/docs", "predict": "POST /predict"}


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(MODELS)}


@app.get("/models")
def models():
    return {key: {"name": MODEL_NAMES[key], "hyperparameters": CFG["models"][key]["hparams"],
                  "test_metrics": CFG["models"][key]["test_metrics"], "best": key == BEST}
            for key in MODELS}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    words = len(req.text.split())
    if words < MIN_WORDS:
        raise HTTPException(status_code=422,
                            detail=f"Text too short: {words} words, at least {MIN_WORDS} needed")
    keys = list(MODELS) if req.model == "all" else [req.model]
    if any(k not in MODELS for k in keys):
        raise HTTPException(status_code=404, detail=f"Model not available: {req.model}")
    return PredictResponse(predictions=[_predict(k, req.text) for k in keys], words=words)
