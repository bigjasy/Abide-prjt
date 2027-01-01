"""Prétraitement final du meilleur modèle M4."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_final_pipeline(estimator) -> Pipeline:
    """Construit le pipeline à réentraîner sur toutes les données disponibles."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )
