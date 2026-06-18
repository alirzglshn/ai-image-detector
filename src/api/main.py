"""FastAPI application entry point for the AI-generated image detector.

Route handlers are intentionally thin — they delegate to `predictor.py` and
let module-level exception handlers translate failures into clean JSON
responses. No business logic lives in this file.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api import config, predictor
from src.api.schemas import HealthResponse, PredictionResponse

logging.basicConfig(level=config.LOG_LEVEL)
log = logging.getLogger(__name__)

app = FastAPI(
    title="AI-Generated Image Detector",
    description="Forensic-feature XGBoost classifier for real vs. AI-generated images.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Exception handlers — the single place HTTP status codes get decided
# ---------------------------------------------------------------------------

@app.exception_handler(predictor.EmptyUploadError)
async def handle_empty_upload(_: Request, __: predictor.EmptyUploadError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "No file uploaded."})


@app.exception_handler(predictor.InvalidImageError)
async def handle_invalid_image(_: Request, __: predictor.InvalidImageError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "Invalid image file."})


@app.exception_handler(predictor.ImageProcessingError)
async def handle_image_processing_error(
    _: Request, __: predictor.ImageProcessingError
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "Could not process image."})


@app.exception_handler(predictor.PredictionExecutionError)
async def handle_prediction_execution_error(
    _: Request, __: predictor.PredictionExecutionError
) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Prediction failed."})


@app.exception_handler(Exception)
async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled exception", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Prediction failed."})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictionResponse)
async def predict(image: UploadFile | None = File(default=None)) -> PredictionResponse:
    if image is None:
        raise predictor.EmptyUploadError("No file uploaded.")

    raw_bytes = await image.read()
    label, confidence = predictor.predict_from_bytes(raw_bytes)
    return PredictionResponse(prediction=label, confidence=confidence)


@app.on_event("startup")
async def warm_up_model() -> None:
    """Load the model at startup so a missing/broken artifact fails fast."""
    predictor.get_model()
    log.info("Model loaded and ready.")
