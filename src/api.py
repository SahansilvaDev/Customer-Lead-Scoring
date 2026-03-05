"""
FastAPI Application — Customer Lead Scoring
============================================
Exposes a POST /predict endpoint that accepts lead features
and returns a conversion prediction with probability.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Customer Lead Scoring API",
    description="Predicts whether a sales lead will convert based on lead attributes.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Load artifacts at startup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))

model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.joblib"))

with open(os.path.join(MODELS_DIR, "feature_columns.json")) as f:
    FEATURE_COLUMNS = json.load(f)

with open(os.path.join(MODELS_DIR, "model_metadata.json")) as f:
    MODEL_META = json.load(f)

NUMERICAL_COLS = [
    "budget", "previous_interaction_count", "lead_age_days",
    "website_visits", "email_open_rate",
]


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class LeadInput(BaseModel):
    industry: str = Field(..., example="Technology")
    country: str = Field(..., example="USA")
    inquiry_type: str = Field(..., example="Product Demo")
    lead_source: str = Field(..., example="Referral")
    company_size: str = Field(..., example="51-200")
    budget: float = Field(..., example=25000.0, gt=0)
    previous_interaction_count: int = Field(..., example=5, ge=0)
    lead_age_days: int = Field(..., example=30, ge=1)
    website_visits: int = Field(..., example=8, ge=0)
    email_open_rate: float = Field(..., example=0.35, ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    prediction: str
    conversion_probability: float
    confidence: float
    model_used: str


# ---------------------------------------------------------------------------
# Helper: preprocess a single lead for inference
# ---------------------------------------------------------------------------
def preprocess_lead(lead: LeadInput) -> pd.DataFrame:
    """Apply the same transformations used during training."""
    data = lead.model_dump()
    df = pd.DataFrame([data])

    # Encode categoricals
    categorical_cols = ["industry", "country", "inquiry_type", "lead_source", "company_size"]
    for col in categorical_cols:
        le = encoders[col]
        known = set(le.classes_)
        val = df[col].iloc[0]
        if val not in known:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown value '{val}' for field '{col}'. "
                       f"Accepted values: {list(le.classes_)}",
            )
        df[col] = le.transform(df[col].astype(str))

    # Feature engineering (must match training)
    df["log_budget"] = np.log1p(df["budget"])
    df["interaction_rate"] = df["previous_interaction_count"] / (df["lead_age_days"] + 1)
    df["engagement_score"] = df["website_visits"] * df["email_open_rate"]
    df["budget_per_visit"] = df["budget"] / (df["website_visits"] + 1)

    # Scale numerical + engineered features
    num_cols = NUMERICAL_COLS + ["log_budget", "interaction_rate", "engagement_score", "budget_per_visit"]
    df[num_cols] = scaler.transform(df[num_cols])

    return df[FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "Customer Lead Scoring API",
        "model": MODEL_META["best_model"],
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(lead: LeadInput):
    """
    Predict whether a lead will convert.

    Returns the predicted class, conversion probability, and confidence.
    """
    X = preprocess_lead(lead)
    prob = model.predict_proba(X)[0]
    predicted_class = int(prob[1] >= 0.5)
    confidence = float(max(prob))

    return PredictionResponse(
        prediction="Converted" if predicted_class == 1 else "Not Converted",
        conversion_probability=round(float(prob[1]), 4),
        confidence=round(confidence, 4),
        model_used=MODEL_META["best_model"],
    )


@app.get("/model-info")
def model_info():
    """Return model metadata and evaluation metrics."""
    return {
        "best_model": MODEL_META["best_model"],
        "evaluation_metrics": MODEL_META["metrics"],
        "feature_columns": FEATURE_COLUMNS,
    }


# ---------------------------------------------------------------------------
# Run with: uvicorn src.api:app --reload
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("API_HOST", "0.0.0.0")
    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run("src.api:app", host=host, port=port, reload=True)
