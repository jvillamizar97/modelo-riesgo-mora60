import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class RiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """Ingeniería de variables de dominio reutilizada del EDA."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if "TiempoActividadAnios" in X.columns:
            X.loc[
                X["TiempoActividadAnios"] > 100,
                "TiempoActividadAnios",
            ] = np.nan

        if {"GastosFamiliares", "GastoArriendo", "Ingresos"}.issubset(X.columns):
            ingresos = X["Ingresos"].replace(0, np.nan)
            carga = (
                X["GastosFamiliares"] + X["GastoArriendo"]
            ) / ingresos
            X["Carga_Financiera"] = carga.replace(
                [np.inf, -np.inf],
                np.nan,
            )

        flags = {
            "Tiene_PersonasCargo": "PersonasCargo",
            "Tiene_Obligaciones": "Obligaciones_SistemaFro",
            "Tiene_GastoArriendo": "GastoArriendo",
            "Tiene_ExperienciaFinanciera": "ExperienciaSectorFinanciero",
        }

        for new_col, source_col in flags.items():
            if source_col in X.columns:
                X[new_col] = (X[source_col] > 0).astype(int)

        if "Edad" in X.columns:
            X["mayores_40"] = np.where(
                X["Edad"] >= 40,
                "Mayor a 40",
                "40 o menos",
            )

        return X


class ExtremeOutlierToNaN(BaseEstimator, TransformerMixin):
    """Marca como NaN outliers extremos usando límites IQR aprendidos en fit."""

    def __init__(self, columns=None, iqr_factor=3.0):
        self.columns = columns
        self.iqr_factor = iqr_factor

    def fit(self, X, y=None):
        cols = (
            self.columns
            or X.select_dtypes(include=np.number).columns.tolist()
        )

        self.columns_ = [
            col for col in cols
            if col in X.columns
        ]
        self.bounds_ = {}

        for col in self.columns_:
            series = pd.to_numeric(
                X[col],
                errors="coerce",
            )

            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1

            if pd.isna(iqr) or iqr == 0:
                self.bounds_[col] = (-np.inf, np.inf)
            else:
                self.bounds_[col] = (
                    q1 - self.iqr_factor * iqr,
                    q3 + self.iqr_factor * iqr,
                )

        return self

    def transform(self, X):
        X = X.copy()

        for col, (lower, upper) in self.bounds_.items():
            if col in X.columns:
                mask = (
                    (X[col] < lower)
                    | (X[col] > upper)
                )
                X.loc[mask, col] = np.nan

        return X


class CorrelationDropper(BaseEstimator, TransformerMixin):
    """Elimina una variable de cada pareja numérica con |corr| > threshold."""

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = (
            X.select_dtypes(include=np.number)
            .corr()
            .abs()
        )

        upper = corr.where(
            np.triu(
                np.ones(corr.shape),
                k=1,
            ).astype(bool)
        )

        self.to_drop_ = [
            col
            for col in upper.columns
            if (upper[col] > self.threshold).any()
        ]

        return self

    def transform(self, X):
        return X.drop(
            columns=[
                col
                for col in self.to_drop_
                if col in X.columns
            ]
        ).copy()
