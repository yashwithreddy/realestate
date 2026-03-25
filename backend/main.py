"""
main.py
-------
FastAPI application exposing:
  POST /predict_roi  →  ROI prediction + 5-year forecast
  GET  /health       →  service health check
  GET  /             →  API info

Run with:
  uvicorn backend.main:app --reload --port 8000
  (from the project root: c:\\Users\\91871\\Downloads\\realestate)
"""

import os
import sys
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# ── Path setup ────────────────────────────────────────────────────────────────
# Add the training/ directory so roi_predictor can import feature_engineering
TRAINING_DIR = os.path.join(os.path.dirname(__file__), "..", "training")
sys.path.insert(0, TRAINING_DIR)

# Also add backend/ directory itself to path so 'schemas' module resolves
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BACKEND_DIR)
from roi_predictor import predict_roi        # noqa: E402  # pylint: disable=wrong-import-position
from schemas import PropertyInput, ROIPredictionResponse  # noqa: E402  # pylint: disable=wrong-import-position

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Real Estate ROI Predictor",
    description=(
        "ML-powered API to predict Return on Investment (ROI) for "
        "real estate properties in India, with 5-year year-wise forecasting."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "service": "Real Estate ROI Predictor",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict_roi": "Predict ROI and 5-year forecast",
            "GET  /health":      "Service health check",
            "GET  /docs":        "Swagger UI",
            "GET  /redoc":       "ReDoc UI",
        },
    }


@app.get("/health", tags=["Info"])
def health():
    return {"status": "ok"}


@app.post(
    "/predict_roi",
    response_model=ROIPredictionResponse,
    tags=["Prediction"],
    summary="Predict real estate ROI and 5-year investment forecast",
)
def predict_roi_endpoint(payload: PropertyInput):
    """
    Accepts property details and returns:
    - ML-estimated price and rent
    - 5-year ROI calculation
    - Year-by-year forecast table
    - Investment rating
    """
    try:
        input_dict = payload.model_dump()

        # Compute optional fields if not provided
        if input_dict.get("price_per_sqft") is None:
            input_dict["price_per_sqft"] = (
                input_dict["price"] / max(input_dict["area"], 1)
            )
        if input_dict.get("rent_per_sqft") is None:
            input_dict["rent_per_sqft"] = (
                input_dict["rent"] / max(input_dict["area"], 1)
            )

        logger.info(
            "Prediction request: location=%s  price=%.0f  rent=%.0f",
            input_dict["location"], input_dict["price"], input_dict["rent"],
        )

        result = predict_roi(input_dict)
        return {**result, "status": "success"}

    except FileNotFoundError as exc:
        logger.error("Model file not found: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=(
                "Models not found. Please run the training pipeline first: "
                "python training/train.py"
            ),
        )
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

# ── Static frontend ───────────────────────────────────────────────────────────
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")
