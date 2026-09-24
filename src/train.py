from pathlib import Path
import json
import math

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.pipeline import build_logistic_pipeline


# ============================================================
# Configuración
# ============================================================

DATA_PATH = Path("data/ProductoNuevo.xlsx")
ARTIFACTS_DIR = Path("artifacts")

TARGET = "Mora60"
DATE_COLUMN = "FFECHA"

DROP_COLUMNS = [
    "ID",
    "Mora30",
    "MoraMax_UltimoSemestre",
]

BEST_PARAMS = {
    "C": 1.7919748782265792,
    "penalty": "l2",
    "class_weight": "balanced",
}

THRESHOLD = 0.50

TEST_FRACTION_PERIODS = 0.20


# ============================================================
# Utilidades
# ============================================================

def parse_fecha(series):
    """
    Convierte FFECHA con formato YYYYMM a datetime.
    """
    return pd.to_datetime(
        series.astype(str),
        format="%Y%m",
        errors="coerce",
    )


def temporal_split(df):
    """
    Separa train/test usando los periodos más recientes
    como test.
    """

    df = df.copy()

    df["_fecha"] = parse_fecha(df[DATE_COLUMN])

    if df["_fecha"].isna().any():
        raise ValueError(
            "Se encontraron valores inválidos en FFECHA."
        )

    periods = sorted(df["_fecha"].unique())

    n_test_periods = max(
        1,
        math.ceil(
            len(periods) * TEST_FRACTION_PERIODS
        )
    )

    test_periods = periods[-n_test_periods:]
    first_test_period = test_periods[0]

    train_df = df[
        df["_fecha"] < first_test_period
    ].copy()

    test_df = df[
        df["_fecha"] >= first_test_period
    ].copy()

    return train_df, test_df


def prepare_xy(df):
    """
    Separa predictores y target eliminando variables
    que no deben entrar al modelo.
    """

    y = df[TARGET].astype(int)

    columns_to_drop = [
        TARGET,
        DATE_COLUMN,
        "_fecha",
        *DROP_COLUMNS,
    ]

    X = df.drop(
        columns=[
            col
            for col in columns_to_drop
            if col in df.columns
        ]
    )

    return X, y


def calculate_metrics(
    y_true,
    y_prob,
    threshold,
):
    """
    Calcula las métricas principales del problema.
    """

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "specificity": specificity,
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            y_prob,
        ),
        "pr_auc": average_precision_score(
            y_true,
            y_prob,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# Entrenamiento
# ============================================================

def main():

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Leyendo datos...")

    df = pd.read_excel(DATA_PATH)

    print(f"Observaciones: {len(df)}")
    print(f"Columnas: {df.shape[1]}")

    # --------------------------------------------------------
    # Evaluación fuera de tiempo
    # --------------------------------------------------------

    train_df, test_df = temporal_split(df)

    X_train, y_train = prepare_xy(
        train_df
    )

    X_test, y_test = prepare_xy(
        test_df
    )

    print("\nSeparación temporal")

    print(
        "Train:",
        train_df["_fecha"]
        .min()
        .strftime("%Y-%m"),
        "a",
        train_df["_fecha"]
        .max()
        .strftime("%Y-%m"),
    )

    print(
        "Test:",
        test_df["_fecha"]
        .min()
        .strftime("%Y-%m"),
        "a",
        test_df["_fecha"]
        .max()
        .strftime("%Y-%m"),
    )

    evaluation_model = (
        build_logistic_pipeline(
            **BEST_PARAMS
        )
    )

    print(
        "\nEntrenando modelo de evaluación..."
    )

    evaluation_model.fit(
        X_train,
        y_train,
    )

    y_prob_test = (
        evaluation_model
        .predict_proba(X_test)[:, 1]
    )

    metrics = calculate_metrics(
        y_test,
        y_prob_test,
        THRESHOLD,
    )

    print(
        "\nMétricas test temporal"
    )

    for name, value in metrics.items():

        if isinstance(value, float):
            print(
                f"{name}: {value:.4f}"
            )
        else:
            print(
                f"{name}: {value}"
            )

    # --------------------------------------------------------
    # Modelo productivo
    # --------------------------------------------------------

    X_full, y_full = prepare_xy(
        df.assign(
            _fecha=parse_fecha(
                df[DATE_COLUMN]
            )
        )
    )

    production_model = (
        build_logistic_pipeline(
            **BEST_PARAMS
        )
    )

    print(
        "\nEntrenando modelo productivo "
        "con todo el histórico..."
    )

    production_model.fit(
        X_full,
        y_full,
    )

    # --------------------------------------------------------
    # Guardar modelo
    # --------------------------------------------------------

    model_path = (
        ARTIFACTS_DIR
        / "model.joblib"
    )

    joblib.dump(
        production_model,
        model_path,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "model_name": "LogisticRegression",
        "model_version": "1.0.0",
        "target": TARGET,
        "threshold": THRESHOLD,
        "hyperparameters": BEST_PARAMS,

        # Muy importante para la API
        "feature_names": list(
            X_full.columns
        ),

        "training_rows": int(
            len(X_full)
        ),

        "training_period_start": (
            parse_fecha(
                df[DATE_COLUMN]
            )
            .min()
            .strftime("%Y-%m")
        ),

        "training_period_end": (
            parse_fecha(
                df[DATE_COLUMN]
            )
            .max()
            .strftime("%Y-%m")
        ),

        "test_metrics": metrics,
    }

    metadata_path = (
        ARTIFACTS_DIR
        / "metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        "\nArtefactos creados:"
    )

    print(model_path)
    print(metadata_path)

    print(
        "\nVariables esperadas por "
        f"el modelo: {len(X_full.columns)}"
    )

    print(
        list(X_full.columns)
    )


if __name__ == "__main__":
    main()