import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class RiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Aplica reglas de dominio e ingeniería de variables
    identificadas durante el EDA.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Valor imposible detectado durante el EDA
        if "TiempoActividadAnios" in X.columns:
            X.loc[
                X["TiempoActividadAnios"] > 100,
                "TiempoActividadAnios"
            ] = np.nan

        # Carga financiera aproximada
        if {
            "GastosFamiliares",
            "GastoArriendo",
            "Ingresos"
        }.issubset(X.columns):

            ingresos = X["Ingresos"].replace(0, np.nan)

            X["Carga_Financiera"] = (
                X["GastosFamiliares"]
                + X["GastoArriendo"]
            ) / ingresos

            X["Carga_Financiera"] = (
                X["Carga_Financiera"]
                .replace([np.inf, -np.inf], np.nan)
            )

        if "PersonasCargo" in X.columns:
            X["Tiene_PersonasCargo"] = (
                X["PersonasCargo"] > 0
            ).astype(int)

        if "Obligaciones_SistemaFro" in X.columns:
            X["Tiene_Obligaciones"] = (
                X["Obligaciones_SistemaFro"] > 0
            ).astype(int)

        if "GastoArriendo" in X.columns:
            X["Tiene_GastoArriendo"] = (
                X["GastoArriendo"] > 0
            ).astype(int)

        if "ExperienciaSectorFinanciero" in X.columns:
            X["Tiene_ExperienciaFinanciera"] = (
                X["ExperienciaSectorFinanciero"] > 0
            ).astype(int)

        if "Edad" in X.columns:
            X["mayores_40"] = np.where(
                X["Edad"] >= 40,
                "Mayor a 40",
                "40 o menos"
            )

        return X


class ExtremeOutlierToNaN(BaseEstimator, TransformerMixin):
    """
    Aprende límites mediante IQR en entrenamiento
    y convierte valores extremadamente atípicos en NaN.

    Posteriormente el imputer del pipeline se encarga
    de estos valores.
    """

    def __init__(self, columns=None, iqr_factor=3.0):
        self.columns = columns
        self.iqr_factor = iqr_factor

    def fit(self, X, y=None):
        X = X.copy()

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
                errors="coerce"
            )

            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1

            if pd.isna(iqr) or iqr == 0:

                self.bounds_[col] = (
                    -np.inf,
                    np.inf
                )

            else:

                self.bounds_[col] = (
                    q1 - self.iqr_factor * iqr,
                    q3 + self.iqr_factor * iqr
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
    """
    Elimina variables numéricas con correlación
    superior al umbral aprendido durante fit.
    """

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):

        X = X.copy()

        numeric = X.select_dtypes(
            include=np.number
        )

        corr = numeric.corr().abs()

        upper = corr.where(
            np.triu(
                np.ones(corr.shape),
                k=1
            ).astype(bool)
        )

        self.to_drop_ = [
            col
            for col in upper.columns
            if any(
                upper[col] > self.threshold
            )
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