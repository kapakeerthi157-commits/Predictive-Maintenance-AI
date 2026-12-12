
from pathlib import Path
from typing import List
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "predictive_maintenance_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(
    title="Predictive Maintenance AI",
    description="Machine-failure risk prediction from supplied sensor readings.",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


class SensorReading(BaseModel):
    machine_type: str = Field(..., pattern="^(L|M|H)$")
    air_temperature: float = Field(..., ge=250, le=350)
    process_temperature: float = Field(..., ge=250, le=400)
    rotational_speed: float = Field(..., ge=0, le=5000)
    torque: float = Field(..., ge=0, le=100)
    tool_wear: float = Field(..., ge=0, le=300)


class BatchReadings(BaseModel):
    readings: List[SensorReading]


def load_metadata():
    if not METADATA_PATH.exists():
        return {}

    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run python src/train_model.py first."
        )

    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load model artifact: {exc}"
        )


def to_frame(reading: SensorReading) -> pd.DataFrame:
    return pd.DataFrame([{
        "Type": reading.machine_type,
        "Air temperature [K]": reading.air_temperature,
        "Process temperature [K]": reading.process_temperature,
        "Rotational speed [rpm]": reading.rotational_speed,
        "Torque [Nm]": reading.torque,
        "Tool wear [min]": reading.tool_wear,
    }], columns=FEATURES)


def predict_one(model, reading: SensorReading):
    frame = to_frame(reading)

    probabilities = model.predict_proba(frame)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        failure_probability = 0.0
    else:
        failure_probability = float(
            probabilities[classes.index(1)]
        )

    metadata = load_metadata()
    threshold = float(metadata.get("threshold", 0.5))

    # Use the threshold selected during validation.
    prediction = failure_probability >= threshold

    # Risk bands are a separate display interpretation.
    if failure_probability >= 0.65:
        risk = "HIGH"
        advice = "Arrange an inspection promptly and assess whether operation should continue."
    elif failure_probability >= 0.35:
        risk = "MEDIUM"
        advice = "Schedule an inspection and monitor the sensor readings."
    else:
        risk = "LOW"
        advice = "No immediate alert from this model; continue routine checks."

    return {
        "predicted_failure": bool(prediction),
        "failure_probability": round(failure_probability, 4),
        "classification_threshold": threshold,
        "risk_level": risk,
        "recommendation": advice,
        "model_prediction": (
            "Failure predicted" if prediction
            else "No failure predicted"
        ),
        "notice": (
            "This is a statistical estimate from supplied readings, "
            "not a guarantee or a live machine connection."
        ),
    }


@app.get("/")
def home():
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_trained": MODEL_PATH.exists(),
        "metadata_available": METADATA_PATH.exists(),
    }


@app.get("/api/model-info")
def model_info():
    if not MODEL_PATH.exists():
        return {
            "trained": False,
            "message": "Train the model using the AI4I 2020 dataset."
        }

    return {
        "trained": True,
        **load_metadata()
    }


@app.post("/api/predict")
def predict(reading: SensorReading):
    model = load_model()
    return predict_one(model, reading)


@app.post("/api/predict-batch")
def predict_batch(payload: BatchReadings):
    if not payload.readings:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one reading."
        )

    if len(payload.readings) > 200:
        raise HTTPException(
            status_code=413,
            detail="Maximum 200 readings per request."
        )

    model = load_model()

    return {
        "count": len(payload.readings),
        "results": [
            predict_one(model, reading)
            for reading in payload.readings
        ]
    }
