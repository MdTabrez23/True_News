import asyncio
import datetime
import json
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    LiveNewsResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
)
from src.inference import load_model_artifacts, predict_text
from src.news_fetcher import refresh_live_news_sync

app = FastAPI(
    title="True News Detection API",
    description="A FastAPI backend for true news verification using a trained TF-IDF model.",
    version="0.1.0",
)

allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/logistic_regression.joblib")
VECTORIZER_PATH = os.getenv("VECTORIZER_PATH", "models/tfidf_vectorizer.joblib")
METRICS_PATH = os.getenv("METRICS_PATH", "models/tfidf_metrics.json")

model = None
vectorizer = None
metrics_data: Optional[dict] = None
live_articles: List[dict] = []
live_news_updated_at: str = datetime.datetime.utcnow().isoformat() + "Z"


def refresh_live_news_cache() -> None:
    global live_articles, live_news_updated_at
    if model is None or vectorizer is None:
        return

    articles = refresh_live_news_sync(model, vectorizer, predict_text)
    live_articles = [article.__dict__ for article in articles]
    live_news_updated_at = datetime.datetime.utcnow().isoformat() + "Z"


@app.on_event("startup")
def load_artifacts() -> None:
    global model, vectorizer, metrics_data
    try:
        model, vectorizer = load_model_artifacts(model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifacts: {exc}")

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
            metrics_data = json.load(metrics_file)
    else:
        metrics_data = None


@app.on_event("startup")
async def start_live_news_refresh() -> None:
    async def _refresh_loop() -> None:
        while True:
            try:
                await asyncio.to_thread(refresh_live_news_cache)
            except Exception as exc:
                print(f"Live news refresh failed: {exc}")
            await asyncio.sleep(60)

    asyncio.create_task(_refresh_loop())


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    result = predict_text(request.text, model, vectorizer)
    return PredictResponse(
        prediction=result["prediction"],
        confidence=result["confidence"],
        raw_label=result["raw_label"],
        model="tfidf",
        evidence_terms=result.get("evidence_terms", []),
    )


@app.get("/live-news", response_model=LiveNewsResponse)
def live_news() -> LiveNewsResponse:
    if not live_articles:
        try:
            refresh_live_news_cache()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Live news refresh failed: {exc}")

    return LiveNewsResponse(updated_at=live_news_updated_at, articles=live_articles)


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    if metrics_data is None:
        raise HTTPException(status_code=404, detail="Metrics not found. Train the model and ensure metrics are saved.")
    return MetricsResponse(**metrics_data)
