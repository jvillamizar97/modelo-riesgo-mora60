"""Train the frozen notebook winner. Run from the project root."""
import json
import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
from src.pipeline import build_final_pipeline, FINAL_PARAMS

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("DATA_PATH", ROOT / "data/ProductoNuevo.xlsx"))
ARTIFACTS = ROOT / "artifacts"
FEATURES = ["ExperienciaSectorFinanciero", "PersonasCargo", "GastosFamiliares",
"GastoArriendo", "TiempoActividadAnios", "OCUPACION", "TIPCONTRATO", "Edad",
"Estado_Civil", "Genero", "Ingresos", "Nivel_Academico", "Tipo_Vivienda",
"TiempoClienteMeses", "Tiempo_SistemaFro", "PORCEND", "Obligaciones_SistemaFro"]
DROP = {"ID", "FFECHA", "Mora60", "Mora30", "MoraMax_UltimoSemestre", "flag_mora_max_60"}
THRESHOLD = .11
# Midpoints of the gaps between the six-decimal score ranges in the supplied image.
CUTS = [.074455, .096707, .123739, .160517]
ACTIONS = ["Aprobar", "Aprobar", "Aprobar con condiciones", "Revisar", "Negar"]
BAD_RATES = [59/863, 75/863, 83/863, 104/863, 183/863]

def parse_ffecha(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        dates = pd.to_datetime(series, errors="coerce")
    else:
        raw = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        dates = pd.to_datetime(raw, format="%Y%m", errors="coerce").fillna(
            pd.to_datetime(series, errors="coerce"))
    return dates.dt.to_period("M").dt.to_timestamp()

def prepare_data(df):
    if not {"Mora60", "FFECHA"} <= set(df):
        raise ValueError("Se requieren Mora60 y FFECHA.")
    if df["Mora60"].isna().any() or not set(df["Mora60"].unique()) <= {0, 1}:
        raise ValueError("Mora60 solo admite 0 y 1 sin nulos.")
    df = df.copy()
    df["FFECHA"] = parse_ffecha(df["FFECHA"])
    if df["FFECHA"].isna().any():
        raise ValueError("FFECHA contiene fechas inválidas.")
    order = ["FFECHA"] + (["ID"] if "ID" in df else [])
    df = df.sort_values(order).reset_index(drop=True)
    actual = [c for c in df if c not in DROP]
    if actual != FEATURES:
        raise ValueError(f"Variables distintas de las del notebook: {actual}")
    months = sorted(df["FFECHA"].unique())
    if len(months) < 3:
        raise ValueError("Se requieren al menos tres meses.")
    cutoff = min(months[1:], key=lambda t: (abs((df["FFECHA"] >= t).mean() - .20),
                                            -pd.Timestamp(t).value))
    train, test = df[df["FFECHA"] < cutoff], df[df["FFECHA"] >= cutoff]
    if train["Mora60"].nunique() != 2 or test["Mora60"].nunique() != 2:
        raise ValueError("Train y test requieren ambas clases.")
    return train, test, pd.Timestamp(cutoff)

def main():
    train, test, cutoff = prepare_data(pd.read_excel(DATA_PATH))
    model = build_final_pipeline().fit(train[FEATURES], train["Mora60"].astype(int))
    scores = model.predict_proba(test[FEATURES])[:, 1]
    tn, fp, fn, tp = map(int, confusion_matrix(test["Mora60"],
                                                scores >= THRESHOLD, labels=[0, 1]).ravel())
    metrics = {"roc_auc": float(roc_auc_score(test["Mora60"], scores)),
               "pr_auc": float(average_precision_score(test["Mora60"], scores)),
               "recall": tp/(tp+fn), "precision": tp/(tp+fp) if tp+fp else 0.0,
               "review_rate": (tp+fp)/len(test), "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    metadata = {
        "model_version": "2.0.0", "model_name": "LogisticRegression",
        "selector_name": "Arboles", "candidate_name": "LogisticRegression | Arboles",
        "model_parameters": FINAL_PARAMS, "raw_feature_names": FEATURES,
        "threshold": THRESHOLD,
        "threshold_policy": {"origin": "OOF temporal del train en el notebook",
                             "minimum_recall": .60, "maximum_review_rate": .45},
        "quintile_policy": {
            "cut_points": CUTS, "actions": ACTIONS, "historical_bad_rates": BAD_RATES,
            "origin": "scores in-sample train y out-of-time test del notebook",
            "note": "Cortes aproximados por redondeo; validar antes de automatizar decisiones."},
        "training": {"rows": len(train),
                     "period_start": train["FFECHA"].min().strftime("%Y-%m"),
                     "period_end": train["FFECHA"].max().strftime("%Y-%m")},
        "test": {"rows": len(test), "positive_cases": int(test["Mora60"].sum()),
                 "bad_rate": float(test["Mora60"].mean()),
                 "period_start": cutoff.strftime("%Y-%m"), "metrics": metrics},
        "probability_note": "predict_proba sin calibración: interpretar como score de riesgo.",
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cutoff": cutoff.strftime("%Y-%m"), "test_metrics": metrics,
                      "artifacts": str(ARTIFACTS)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
