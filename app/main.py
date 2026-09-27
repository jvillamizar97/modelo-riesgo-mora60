"""API de score de mora y decisión por quintiles históricos."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

def load_artifacts():
    model_path = ARTIFACTS / "model.joblib"
    metadata_path = ARTIFACTS / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise RuntimeError("Faltan artifacts/model.joblib o artifacts/metadata.json; ejecuta train.py.")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("El modelo no implementa predict_proba.")
    policy = metadata["quintile_policy"]
    if len(policy["cut_points"]) != 4 or len(policy["actions"]) != 5:
        raise RuntimeError("La política de quintiles está incompleta.")
    return model, metadata

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.metadata = load_artifacts()
    yield

class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]]

app = FastAPI(title="Mora60 Risk Screening API", version="2.0.0",
              description="Score de mora y propuesta de decisión según quintiles históricos.",
              lifespan=lifespan)

@app.get("/health")
def health():
    meta = app.state.metadata
    return {"status": "ok", "model": meta["candidate_name"],
            "version": meta["model_version"]}

@app.get("/metadata")
def get_metadata():
    meta = app.state.metadata
    return {"model_name": meta["model_name"], "selector_name": meta["selector_name"],
            "model_version": meta["model_version"], "expected_features": meta["raw_feature_names"],
            "quintile_policy": meta["quintile_policy"],
            "threshold_alerta": meta["threshold"], "test": meta["test"],
            "probability_note": meta["probability_note"]}

def score_instances(instances, model, metadata):
    if not instances:
        raise ValueError("instances no puede estar vacío")
    expected = metadata["raw_feature_names"]
    for i, item in enumerate(instances):
        missing = [name for name in expected if name not in item]
        if missing:
            raise ValueError(f"Instancia {i}: faltan variables {missing}")
        forbidden = {"Mora60", "Mora30", "MoraMax_UltimoSemestre", "flag_mora_max_60"}
        if forbidden & set(item):
            raise ValueError(f"Instancia {i}: contiene variable con fuga de información.")
    X = pd.DataFrame(instances)[expected].copy()
    # JSON null se convierte en NaN para los imputadores del pipeline.
    for col in X.select_dtypes(exclude="object").columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    prob = model.predict_proba(X)[:, 1]
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise RuntimeError("El modelo devolvió scores inválidos.")
    policy = metadata["quintile_policy"]
    result = []
    for score in prob:
        score = float(score)
        index = int(np.searchsorted(policy["cut_points"], score, side="right"))
        result.append({
            "score_mora60": round(score, 6),
            "decision_propuesta": policy["actions"][index],
        })
    return {"n_instances": len(result),
            "predictions": result,
            }

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return score_instances(request.instances, app.state.model, app.state.metadata)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
