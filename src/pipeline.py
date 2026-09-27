import itertools

import numpy as np

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    CorrelationDropper,
    ExtremeOutlierToNaN,
    RiskFeatureEngineer,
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
    """Construye el mismo preprocesamiento utilizado en el notebook."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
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

    return Pipeline([
        ("feature_engineering", RiskFeatureEngineer()),
        (
            "extreme_outliers",
            ExtremeOutlierToNaN(
                columns=CONTINUOUS_FOR_OUTLIERS,
                iqr_factor=3.0,
            ),
        ),
        (
            "correlation_filter",
            CorrelationDropper(threshold=0.90),
        ),
        ("preprocessor", preprocessor),
    ])


def build_models(scale_pos_weight):
    """Modelos candidatos equivalentes a los del notebook refactorizado."""

    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="liblinear",
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            thread_count=1,
        ),
    }


def build_feature_selectors():
    """Selectores comparados en el notebook: ninguno, L1 y árboles."""

    return {
        "SinSeleccion": "passthrough",
        "L1": SelectFromModel(
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.10,
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
            threshold=1e-8,
        ),
        "Arboles": SelectFromModel(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=6,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            threshold="median",
        ),
    }


def make_model_pipeline(model, feature_selector):
    """Ensambla features -> selector -> modelo."""

    return Pipeline([
        ("features", clone(build_feature_pipeline())),
        (
            "selector",
            (
                "passthrough"
                if feature_selector == "passthrough"
                else clone(feature_selector)
            ),
        ),
        ("model", clone(model)),
    ])


# Resultado congelado de la optimización temporal del notebook.
FINAL_PARAMS = {
    "model__C": 6.629213133866132,
    "model__penalty": "l1",
    "model__class_weight": None,
    "selector__estimator__max_depth": 5,
    "selector__estimator__min_samples_leaf": 16,
    "selector__threshold": "1.25*mean",
}


def build_final_pipeline():
    """Modelo ganador: LogisticRegression | Arboles, con parámetros congelados."""
    model = LogisticRegression(max_iter=3000, solver="liblinear", random_state=RANDOM_STATE)
    selected = build_feature_selectors()["Arboles"]
    return make_model_pipeline(model, selected).set_params(**FINAL_PARAMS)


def build_candidates(y_train):
    """Construye todas las combinaciones modelo + selector."""

    counts = np.bincount(np.asarray(y_train, dtype=int))
    if len(counts) < 2 or counts[1] == 0:
        raise ValueError(
            "El train debe contener observaciones de ambas clases."
        )

    neg, pos = counts[0], counts[1]
    scale_pos_weight = neg / pos

    models = build_models(scale_pos_weight)
    feature_selectors = build_feature_selectors()

    candidates = {}
    candidate_meta = {}

    for (model_name, model), (selector_name, feature_selector) in itertools.product(
        models.items(),
        feature_selectors.items(),
    ):
        name = f"{model_name} | {selector_name}"

        candidates[name] = make_model_pipeline(
            model,
            feature_selector,
        )

        candidate_meta[name] = {
            "model_name": model_name,
            "selector_name": selector_name,
        }

    return candidates, candidate_meta, scale_pos_weight


def suggest_model_params(
    trial,
    model_name,
    scale_pos_weight,
):
    """Espacios de búsqueda Optuna equivalentes a los del notebook."""

    if model_name == "LogisticRegression":
        return {
            "model__C": trial.suggest_float(
                "model__C",
                1e-3,
                1e2,
                log=True,
            ),
            "model__penalty": trial.suggest_categorical(
                "model__penalty",
                ["l1", "l2"],
            ),
            "model__class_weight": trial.suggest_categorical(
                "model__class_weight",
                [None, "balanced"],
            ),
        }

    if model_name == "KNN":
        return {
            "model__n_neighbors": trial.suggest_int(
                "model__n_neighbors",
                3,
                60,
            ),
            "model__weights": trial.suggest_categorical(
                "model__weights",
                ["uniform", "distance"],
            ),
            "model__p": trial.suggest_categorical(
                "model__p",
                [1, 2],
            ),
            "model__leaf_size": trial.suggest_int(
                "model__leaf_size",
                15,
                60,
            ),
        }

    if model_name == "XGBoost":
        return {
            "model__n_estimators": trial.suggest_int(
                "model__n_estimators",
                150,
                800,
                step=50,
            ),
            "model__max_depth": trial.suggest_int(
                "model__max_depth",
                2,
                8,
            ),
            "model__learning_rate": trial.suggest_float(
                "model__learning_rate",
                0.01,
                0.30,
                log=True,
            ),
            "model__subsample": trial.suggest_float(
                "model__subsample",
                0.60,
                1.00,
            ),
            "model__colsample_bytree": trial.suggest_float(
                "model__colsample_bytree",
                0.60,
                1.00,
            ),
            "model__min_child_weight": trial.suggest_int(
                "model__min_child_weight",
                1,
                12,
            ),
            "model__gamma": trial.suggest_float(
                "model__gamma",
                0.0,
                1.0,
            ),
            "model__reg_alpha": trial.suggest_float(
                "model__reg_alpha",
                1e-4,
                10.0,
                log=True,
            ),
            "model__reg_lambda": trial.suggest_float(
                "model__reg_lambda",
                1e-3,
                20.0,
                log=True,
            ),
            "model__scale_pos_weight": trial.suggest_float(
                "model__scale_pos_weight",
                max(1.0, 0.5 * scale_pos_weight),
                max(1.01, 2.0 * scale_pos_weight),
                log=True,
            ),
        }

    if model_name == "LightGBM":
        return {
            "model__n_estimators": trial.suggest_int(
                "model__n_estimators",
                150,
                800,
                step=50,
            ),
            "model__num_leaves": trial.suggest_int(
                "model__num_leaves",
                10,
                100,
            ),
            "model__max_depth": trial.suggest_categorical(
                "model__max_depth",
                [-1, 3, 4, 5, 6, 8, 10],
            ),
            "model__learning_rate": trial.suggest_float(
                "model__learning_rate",
                0.01,
                0.30,
                log=True,
            ),
            "model__subsample": trial.suggest_float(
                "model__subsample",
                0.60,
                1.00,
            ),
            "model__colsample_bytree": trial.suggest_float(
                "model__colsample_bytree",
                0.60,
                1.00,
            ),
            "model__min_child_samples": trial.suggest_int(
                "model__min_child_samples",
                10,
                80,
            ),
            "model__reg_alpha": trial.suggest_float(
                "model__reg_alpha",
                1e-4,
                10.0,
                log=True,
            ),
            "model__reg_lambda": trial.suggest_float(
                "model__reg_lambda",
                1e-3,
                20.0,
                log=True,
            ),
            "model__class_weight": trial.suggest_categorical(
                "model__class_weight",
                [None, "balanced"],
            ),
        }

    if model_name == "CatBoost":
        return {
            "model__iterations": trial.suggest_int(
                "model__iterations",
                150,
                800,
                step=50,
            ),
            "model__depth": trial.suggest_int(
                "model__depth",
                3,
                9,
            ),
            "model__learning_rate": trial.suggest_float(
                "model__learning_rate",
                0.01,
                0.30,
                log=True,
            ),
            "model__l2_leaf_reg": trial.suggest_float(
                "model__l2_leaf_reg",
                1e-2,
                30.0,
                log=True,
            ),
            "model__random_strength": trial.suggest_float(
                "model__random_strength",
                0.0,
                2.0,
            ),
            "model__auto_class_weights": trial.suggest_categorical(
                "model__auto_class_weights",
                [None, "Balanced", "SqrtBalanced"],
            ),
        }

    raise ValueError(
        f"No existe espacio Optuna para el modelo {model_name}."
    )


def suggest_selector_params(
    trial,
    selector_name,
):
    """Espacios de búsqueda Optuna para el selector ganador."""

    if selector_name == "SinSeleccion":
        return {}

    if selector_name == "L1":
        return {
            "selector__estimator__C": trial.suggest_float(
                "selector__estimator__C",
                0.01,
                2.0,
                log=True,
            ),
        }

    if selector_name == "Arboles":
        return {
            "selector__estimator__max_depth": trial.suggest_int(
                "selector__estimator__max_depth",
                3,
                10,
            ),
            "selector__estimator__min_samples_leaf": trial.suggest_int(
                "selector__estimator__min_samples_leaf",
                3,
                20,
            ),
            "selector__threshold": trial.suggest_categorical(
                "selector__threshold",
                ["median", "mean", "1.25*mean"],
            ),
        }

    raise ValueError(
        f"No existe espacio Optuna para el selector {selector_name}."
    )
