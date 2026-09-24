from pathlib import Path
from typing import Any
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ============================================================
# Rutas de artefactos
# ============================================================

MODEL_PATH = Path("artifacts/model.joblib")
METADATA_PATH = Path("artifacts/metadata.json")


# ============================================================
# Carga del modelo
# ============================================================

if not MODEL_PATH.exists():
    raise RuntimeError(
        "No se encontró artifacts/model.joblib"
    )

if not METADATA_PATH.exists():
    raise RuntimeError(
        "No se encontró artifacts/metadata.json"
    )


model = joblib.load(MODEL_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8",
) as file:
    metadata = json.load(file)


THRESHOLD = float(metadata["threshold"])


# Variables originales que espera el pipeline
# Se recuperan del metadata generado durante el entrenamiento
EXPECTED_FEATURES = metadata["feature_names"]


# ============================================================
# Esquema de entrada
# ============================================================

class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]]


# ============================================================
# API
# ============================================================

app = FastAPI(
    title="Mora60 Risk Model",
    version=metadata["model_version"],
    description=(
        "Servicio de inferencia para estimar "
        "probabilidad de mora superior a 60 días."
    ),
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": metadata["model_name"],
        "version": metadata["model_version"],
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        if not request.instances:
            raise HTTPException(
                status_code=400,
                detail="instances no puede estar vacío",
            )

        X = pd.DataFrame(
            request.instances
        )

        # ----------------------------------------------------
        # Validar columnas
        # ----------------------------------------------------

        missing_columns = [
            col
            for col in EXPECTED_FEATURES
            if col not in X.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Faltan variables requeridas",
                    "missing_columns": missing_columns,
                },
            )

        # Ignorar columnas adicionales y mantener orden
        X = X[EXPECTED_FEATURES]

        # ----------------------------------------------------
        # Inferencia
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            X
        )[:, 1]

        predictions = []

        for probability in probabilities:

            probability = float(probability)

            classification = int(
                probability >= THRESHOLD
            )

            predictions.append(
                {
                    "probabilidad_mora60": round(
                        probability,
                        6,
                    ),
                    "clasificacion": classification,
                    "riesgo": (
                        "alto"
                        if classification == 1
                        else "bajo"
                    ),
                    "threshold": THRESHOLD,
                    "model_version": metadata[
                        "model_version"
                    ],
                }
            )

        return {
            "predictions": predictions
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )