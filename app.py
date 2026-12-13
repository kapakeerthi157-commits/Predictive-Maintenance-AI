
from pathlib import Path
from typing import List
from functools import lru_cache
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "predictive_maintenance_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Predictive Maintenance AI",
    description="Machine failure risk prediction using machine sensor readings.",
    version="1.2.0"
)


# --------------------------------------------------
# MODEL FEATURES
# Keep this order identical to model training.
# --------------------------------------------------

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# --------------------------------------------------
# REQUEST DATA VALIDATION
# --------------------------------------------------

class SensorReading(BaseModel):

    machine_type: str = Field(..., pattern="^(L|M|H)$")

    air_temperature: float = Field(..., ge=250, le=350)

    process_temperature: float = Field(..., ge=250, le=400)

    rotational_speed: float = Field(..., ge=0, le=5000)

    torque: float = Field(..., ge=0, le=100)

    tool_wear: float = Field(..., ge=0, le=300)


class BatchReadings(BaseModel):

    readings: List[SensorReading]


# --------------------------------------------------
# LOAD MODEL METADATA
# --------------------------------------------------

def load_metadata():

    if not METADATA_PATH.exists():
        return {}

    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


# --------------------------------------------------
# LOAD TRAINED ML MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise HTTPException(
            status_code=503,
            detail="Trained model file is missing."
        )

    try:

        model = joblib.load(MODEL_PATH)

        return model

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {str(exc)}"
        )


# --------------------------------------------------
# CONVERT SENSOR INPUT INTO MODEL DATAFRAME
# --------------------------------------------------

def to_frame(reading: SensorReading):

    data = {
        "Type": reading.machine_type,
        "Air temperature [K]": reading.air_temperature,
        "Process temperature [K]": reading.process_temperature,
        "Rotational speed [rpm]": reading.rotational_speed,
        "Torque [Nm]": reading.torque,
        "Tool wear [min]": reading.tool_wear
    }

    return pd.DataFrame([data], columns=FEATURES)


# --------------------------------------------------
# PREDICT FAILURE FOR ONE MACHINE
# --------------------------------------------------

def predict_one(model, reading: SensorReading):

    frame = to_frame(reading)

    try:

        probabilities = model.predict_proba(frame)[0]

        classes = list(model.classes_)

        if 1 not in classes:

            failure_probability = 0.0

        else:

            failure_probability = float(
                probabilities[classes.index(1)]
            )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        )

    metadata = load_metadata()

    threshold = float(metadata.get("threshold", 0.46))

    predicted_failure = failure_probability >= threshold

    # Risk classification

    if failure_probability >= 0.65:

        risk_level = "HIGH"

        recommendation = (
            "Arrange an inspection promptly and assess "
            "whether operation should continue."
        )

    elif failure_probability >= 0.35:

        risk_level = "MEDIUM"

        recommendation = (
            "Schedule an inspection and monitor "
            "the sensor readings."
        )

    else:

        risk_level = "LOW"

        recommendation = (
            "No immediate alert from this model; "
            "continue routine checks."
        )

    return {

        "predicted_failure": bool(predicted_failure),

        "failure_probability": round(
            failure_probability, 4
        ),

        "classification_threshold": threshold,

        "risk_level": risk_level,

        "recommendation": recommendation,

        "model_prediction": (
            "Failure predicted"
            if predicted_failure
            else "No failure predicted"
        ),

        "notice": (
            "This is a statistical estimate from supplied "
            "readings, not a guarantee or a live machine connection."
        )
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {

        "status": "ok",

        "model_trained": MODEL_PATH.is_file(),

        "metadata_available": METADATA_PATH.is_file(),

        "model_file": MODEL_PATH.name,

        "metadata_file": METADATA_PATH.name
    }


# --------------------------------------------------
# MODEL PERFORMANCE INFORMATION
# --------------------------------------------------

@app.get("/api/model-info")
def model_info():

    if not MODEL_PATH.is_file():

        raise HTTPException(
            status_code=503,
            detail="Trained model file is not available."
        )

    metadata = load_metadata()

    if not metadata:

        raise HTTPException(
            status_code=503,
            detail="Model metadata file is missing or invalid."
        )

    return {
        "trained": True,
        **metadata
    }


# --------------------------------------------------
# SINGLE MACHINE PREDICTION
# --------------------------------------------------

@app.post("/api/predict")
def predict(reading: SensorReading):

    model = load_model()

    return predict_one(model, reading)


# --------------------------------------------------
# BATCH MACHINE PREDICTION
# --------------------------------------------------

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

    results = [
        predict_one(model, reading)
        for reading in payload.readings
    ]

    return {

        "count": len(results),

        "results": results
    }
