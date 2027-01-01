"""Algorithmes M4 et grilles d'hyperparamètres candidates."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

from src.fusion.M4 import config_m4 as cfg


def _select_then(classifier, n_features=None) -> Pipeline:
    # Sélecteur ajusté uniquement sur les données d'entraînement de chaque pli.
    k = n_features or cfg.N_SELECTED_FEATURES
    return Pipeline(
        [
            ("select", SelectKBest(f_classif, k=k)),
            ("classifier", classifier),
        ]
    )


def build_m4_candidates() -> list[dict]:
    candidates = []
    counts = {}

    def add(algorithm, params, estimator):
        counts[algorithm] = counts.get(algorithm, 0) + 1
        candidates.append(
            {
                "candidate": f"{algorithm}_{counts[algorithm]:02d}",
                "algorithm": algorithm,
                "params": params,
                "estimator": estimator,
            }
        )

    # Référence fMRI de la PR (#1), gardée sur toutes les variables M4.
    # Le calcul complet est plus coûteux; les autres réglages logistiques
    # utilisent une sélection des 1 000 variables apprise dans chaque pli.
    add(
        "LogisticRegression",
        {"C": 0.005, "selected_features": "all", "class_weight": None},
        LogisticRegression(
            C=0.005,
            solver="lbfgs",
            max_iter=2000,
            random_state=0,
        ),
    )

    for c_value in [0.001, 0.005, 0.01]:
        add(
            "LogisticRegression",
            {
                "C": c_value,
                "selected_features": 1000,
                "class_weight": "balanced",
            },
            _select_then(
                LogisticRegression(
                    C=c_value,
                    solver="lbfgs",
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=cfg.RANDOM_STATE,
                ),
                n_features=1000,
            ),
        )

    for c_value in [0.01, 0.1]:
        add(
            "SVM_linear",
            {"C": c_value, "selected_features": cfg.N_SELECTED_FEATURES},
            _select_then(
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=cfg.RANDOM_STATE,
                    ),
                    method="sigmoid",
                    cv=3,
                )
            ),
        )

    for c_value in [0.1, 1.0]:
        add(
            "SVM_RBF",
            {"C": c_value, "gamma": "scale", "selected_features": cfg.N_SELECTED_FEATURES},
            _select_then(
                SVC(
                    kernel="rbf",
                    C=c_value,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=cfg.RANDOM_STATE,
                )
            ),
        )

    for params in [
        {"n_estimators": 250, "max_depth": 4, "min_samples_leaf": 5},
        {"n_estimators": 400, "max_depth": 6, "min_samples_leaf": 4},
    ]:
        add(
            "RandomForest",
            {**params, "selected_features": cfg.N_SELECTED_FEATURES},
            _select_then(
                RandomForestClassifier(
                    **params,
                    max_features=0.3,
                    class_weight="balanced_subsample",
                    random_state=cfg.RANDOM_STATE,
                    n_jobs=1,
                )
            ),
        )

    for params in [
        {"n_estimators": 250, "min_samples_leaf": 5},
        {"n_estimators": 400, "min_samples_leaf": 4},
    ]:
        add(
            "ExtraTrees",
            {**params, "selected_features": cfg.N_SELECTED_FEATURES},
            _select_then(
                ExtraTreesClassifier(
                    **params,
                    max_features=0.3,
                    class_weight="balanced",
                    random_state=cfg.RANDOM_STATE,
                    n_jobs=1,
                )
            ),
        )

    for params in [
        {"hidden_layer_sizes": (64, 32), "alpha": 0.05},
        {"hidden_layer_sizes": (128, 64), "alpha": 0.5},
    ]:
        add(
            "MLP_no_dropout",
            {**params, "selected_features": cfg.N_SELECTED_FEATURES},
            _select_then(
                MLPClassifier(
                    **params,
                    activation="relu",
                    solver="adam",
                    batch_size=64,
                    learning_rate_init=0.001,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=20,
                    random_state=cfg.RANDOM_STATE,
                )
            ),
        )

    try:
        from src.fusion.M2.model_m2 import DropoutMLPClassifier

        for params in [
            {"dropout": 0.15, "weight_decay": 0.001},
            {"dropout": 0.35, "weight_decay": 0.01},
        ]:
            add(
                "MLP_dropout",
                {**params, "selected_features": cfg.N_SELECTED_FEATURES},
                _select_then(
                    DropoutMLPClassifier(
                        hidden_sizes=(64, 32),
                        learning_rate=0.001,
                        batch_size=64,
                        max_epochs=100,
                        patience=12,
                        validation_fraction=0.15,
                        random_state=cfg.RANDOM_STATE,
                        n_threads=1,
                        **params,
                    )
                ),
            )
    except Exception as exc:
        print(f"[M4] MLP avec dropout ignoré : {exc}")

    try:
        from xgboost import XGBClassifier

        for params in [
            {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.03},
            {"n_estimators": 350, "max_depth": 2, "learning_rate": 0.02},
        ]:
            add(
                "XGBoost",
                {**params, "selected_features": cfg.N_SELECTED_FEATURES},
                _select_then(
                    XGBClassifier(
                        **params,
                        min_child_weight=5,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=10.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=cfg.RANDOM_STATE,
                        n_jobs=1,
                        verbosity=0,
                    )
                ),
            )
    except Exception as exc:
        print(f"[M4] XGBoost ignoré : {exc}")

    try:
        from lightgbm import LGBMClassifier

        for params in [
            {"n_estimators": 200, "num_leaves": 7, "learning_rate": 0.03},
            {"n_estimators": 350, "num_leaves": 7, "learning_rate": 0.02},
        ]:
            add(
                "LightGBM",
                {**params, "selected_features": cfg.N_SELECTED_FEATURES},
                _select_then(
                    LGBMClassifier(
                        **params,
                        max_depth=-1,
                        min_child_samples=30,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_lambda=10.0,
                        class_weight="balanced",
                        random_state=cfg.RANDOM_STATE,
                        n_jobs=1,
                        verbosity=-1,
                    )
                ),
            )
    except Exception as exc:
        print(f"[M4] LightGBM ignoré : {exc}")

    return candidates
