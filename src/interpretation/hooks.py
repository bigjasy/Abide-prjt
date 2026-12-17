"""Ce qu'on garde de chaque modèle externe pour l'interprétation (rôle 5).

Appelé par ``nested_leave_site_out`` sur le modèle réajusté des 17 sites,
avec les données (déjà prétraitées) du site tenu à l'écart.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

MAX_FEATURES_FOR_PERMUTATION = 1000
N_REPEATS = 5


def interpretation_hook(model, X_test, y_test, feature_names, seed) -> dict:
    out = {"coef": None, "auc_drop": None}
    coef = getattr(model, "coef_", None)
    if coef is not None:
        # Données standardisées : un coefficient = effet d'un écart-type.
        out["coef"] = np.asarray(coef, dtype=float).ravel()
    if len(feature_names) <= MAX_FEATURES_FOR_PERMUTATION and np.unique(y_test).size == 2:
        out["auc_drop"] = permutation_auc_drop(model, X_test, y_test, seed)
    return out


def permutation_auc_drop(model, X, y, seed, n_repeats: int = N_REPEATS) -> np.ndarray:
    """Baisse d'AUC quand on mélange une variable dans le site de test."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, _scores(model, X))
    drops = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        shuffled = X.copy()
        total = 0.0
        for _ in range(n_repeats):
            shuffled[:, j] = rng.permutation(X[:, j])
            total += base - roc_auc_score(y, _scores(model, shuffled))
        drops[j] = total / n_repeats
    return drops


def _scores(model, X):
    # L'AUC ne dépend que du rang : decision_function suffit et évite le calcul
    # des probabilités (Platt), coûteux pour le SVM.
    if hasattr(model, "decision_function"):
        sign = 1.0 if list(model.classes_) == [0, 1] else -1.0
        return sign * model.decision_function(X)
    positive = list(model.classes_).index(1)
    return model.predict_proba(X)[:, positive]
