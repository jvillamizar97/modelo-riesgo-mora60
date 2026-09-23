import numpy as np

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    RiskFeatureEngineer,
    ExtremeOutlierToNaN,
    CorrelationDropper,
)


RANDOM_STATE = 42


CONTINUOUS_FOR_OUTLIERS = [
    "Ingresos",
    "GastosFamiliares",
    "GastoArriendo",
    "PORCEND",
    "Edad",
    "TiempoClienteMeses",
    "Tiempo_SistemaFro",
    "TiempoActividadAnios",
]


def build_feature_pipeline():
    """
    Construye el pipeline completo de transformación utilizado
    antes del modelo de clasificación.
    """

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
                sparse_output=False,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                selector(dtype_include=np.number),
            ),
            (
                "cat",
                categorical_pipeline,
                selector(dtype_exclude=np.number),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    feature_pipeline = Pipeline([
        (
            "feature_engineering",
            RiskFeatureEngineer(),
        ),
        (
            "extreme_outliers",
            ExtremeOutlierToNaN(
                columns=CONTINUOUS_FOR_OUTLIERS,
                iqr_factor=3.0,
            ),
        ),
        (
            "correlation_filter",
            CorrelationDropper(
                threshold=0.90,
            ),
        ),
        (
            "preprocessor",
            preprocessor,
        ),
    ])

    return feature_pipeline


def build_logistic_pipeline(
    C=1.0,
    penalty="l2",
    class_weight="balanced",
):
    """
    Construye el pipeline completo para la regresión logística.

    Los parámetros pueden reemplazarse por los encontrados
    mediante Optuna.
    """

    model = LogisticRegression(
        C=C,
        penalty=penalty,
        class_weight=class_weight,
        solver="liblinear",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        (
            "features",
            build_feature_pipeline(),
        ),
        (
            "model",
            model,
        ),
    ])

    return pipeline