"""Recherche de plusieurs hyperparamètres pour chaque candidat M2."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config_m2 as cfg
from .model_m2 import DropoutMLPClassifier


# Réduis ce nombre à 0 pour aller plus vite.
# 300 bootstrap par configuration donne des intervalles exploratoires.
N_BOOTSTRAP_PAR_CONFIGURATION = 300


def _metrics(y_true, y_score):
    """Métriques avec le seuil 0,5 utilisé par le benchmark précédent."""

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_TSA": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall_sensitivity_TSA": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity_control": float(specificity),
        "f1_TSA": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return values, y_pred


def _candidate_list():
    """Construis les configurations candidates, avec des paramètres explicites."""

    candidates = []
    counters = {}

    def add(algorithm, params, estimator):
        counters[algorithm] = counters.get(algorithm, 0) + 1
        name = f"{algorithm}_{counters[algorithm]:02d}"
        candidates.append(
            {
                "candidate": name,
                "algorithm": algorithm,
                "params": params,
                "estimator": estimator,
            }
        )

    # Régression logistique : force de régularisation C.
    for c_value in [0.001, 0.01, 0.1, 1.0]:
        params = {"C": c_value}
        add(
            "LogisticRegression",
            params,
            LogisticRegression(
                C=c_value,
                solver="lbfgs",
                max_iter=5000,
                class_weight="balanced",
                random_state=42,
            ),
        )

    # SVM RBF : C et gamma.
    rbf_settings = [
        {"C": 0.1, "gamma": "scale"},
        {"C": 1.0, "gamma": "scale"},       # configuration précédente
        {"C": 10.0, "gamma": "scale"},
        {"C": 1.0, "gamma": 0.0005},
        {"C": 1.0, "gamma": 0.001},
        {"C": 10.0, "gamma": 0.002},
    ]
    for params in rbf_settings:
        add(
            "SVM_RBF",
            params,
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=42,
                **params,
            ),
        )

    # SVM linéaire : force de régularisation C.
    for c_value in [0.01, 0.1, 1.0, 10.0]:
        params = {"C": c_value}
        add(
            "SVM_linear",
            params,
            SVC(
                kernel="linear",
                probability=True,
                class_weight="balanced",
                random_state=42,
                **params,
            ),
        )

    # Random Forest : profondeur, taille minimale des feuilles et variables.
    rf_settings = [
        {"n_estimators": 400, "max_depth": 6, "min_samples_leaf": 4,
         "max_features": 0.3},  # configuration précédente
        {"n_estimators": 400, "max_depth": 4, "min_samples_leaf": 5,
         "max_features": 0.1},
        {"n_estimators": 600, "max_depth": 8, "min_samples_leaf": 5,
         "max_features": 0.3},
        {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 10,
         "max_features": 0.1},
    ]
    for params in rf_settings:
        add(
            "RandomForest",
            params,
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
                **params,
            ),
        )

    # ExtraTrees : même type de recherche avec arbres plus aléatoires.
    extra_settings = [
        {"n_estimators": 400, "min_samples_leaf": 4,
         "max_features": 0.3},  # configuration précédente
        {"n_estimators": 400, "min_samples_leaf": 5,
         "max_features": 0.1},
        {"n_estimators": 600, "min_samples_leaf": 5,
         "max_features": 0.3},
        {"n_estimators": 600, "min_samples_leaf": 10,
         "max_features": 0.1},
    ]
    for params in extra_settings:
        add(
            "ExtraTrees",
            params,
            ExtraTreesClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
                **params,
            ),
        )

    # XGBoost : profondeur, learning_rate, nombre d'arbres et min_child_weight.
    try:
        from xgboost import XGBClassifier

        xgb_settings = [
            {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.03,
             "min_child_weight": 5, "reg_lambda": 10.0},  # précédent
            {"n_estimators": 200, "max_depth": 1, "learning_rate": 0.03,
             "min_child_weight": 10, "reg_lambda": 15.0},
            {"n_estimators": 400, "max_depth": 2, "learning_rate": 0.02,
             "min_child_weight": 10, "reg_lambda": 20.0},
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03,
             "min_child_weight": 5, "reg_lambda": 10.0},
        ]
        for params in xgb_settings:
            add(
                "XGBoost",
                params,
                XGBClassifier(
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=42,
                    n_jobs=1,
                    verbosity=0,
                    **params,
                ),
            )
    except Exception as exc:
        print(f"[M2] XGBoost ignoré : {exc}")

    # LightGBM : nombre de feuilles, taille minimale des feuilles et learning rate.
    try:
        from lightgbm import LGBMClassifier

        lgbm_settings = [
            {"n_estimators": 300, "learning_rate": 0.03,
             "num_leaves": 7, "min_child_samples": 30,
             "reg_lambda": 10.0},  # précédent
            {"n_estimators": 150, "learning_rate": 0.05,
             "num_leaves": 3, "min_child_samples": 40,
             "reg_lambda": 10.0},
            {"n_estimators": 500, "learning_rate": 0.02,
             "num_leaves": 7, "min_child_samples": 50,
             "reg_lambda": 20.0},
            {"n_estimators": 300, "learning_rate": 0.03,
             "num_leaves": 15, "min_child_samples": 50,
             "reg_lambda": 20.0},
        ]
        for params in lgbm_settings:
            add(
                "LightGBM",
                params,
                LGBMClassifier(
                    max_depth=-1,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                    verbosity=-1,
                    **params,
                ),
            )
    except Exception as exc:
        print(f"[M2] LightGBM ignoré : {exc}")

    # MLP scikit-learn sans dropout.
    mlp_settings = [
        {"hidden_layer_sizes": (64, 32), "alpha": 0.05},  # précédent
        {"hidden_layer_sizes": (32,), "alpha": 0.1},
        {"hidden_layer_sizes": (64, 32), "alpha": 0.1},
        {"hidden_layer_sizes": (128, 64), "alpha": 0.5},
    ]
    for params in mlp_settings:
        add(
            "MLP_no_dropout",
            params,
            MLPClassifier(
                activation="relu",
                solver="adam",
                batch_size=64,
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=42,
                **params,
            ),
        )

    # MLP PyTorch avec dropout.
    try:
        import torch  # noqa: F401

        dropout_settings = [
            {"dropout": 0.30, "weight_decay": 0.01},  # précédent
            {"dropout": 0.15, "weight_decay": 0.001},
            {"dropout": 0.30, "weight_decay": 0.001},
            {"dropout": 0.45, "weight_decay": 0.05},
        ]
        for params in dropout_settings:
            add(
                "MLP_dropout",
                params,
                DropoutMLPClassifier(
                    hidden_sizes=(64, 32),
                    learning_rate=0.001,
                    batch_size=64,
                    max_epochs=120,
                    patience=15,
                    validation_fraction=0.15,
                    random_state=42,
                    n_threads=1,
                    **params,
                ),
            )
    except Exception as exc:
        print(f"[M2] MLP_dropout ignoré : installe PyTorch ({exc})")

    return candidates


def run_hyperparameter_search():
    features_path = cfg.FUSED_DATA_DIR / "M2_early_fusion_features.csv"
    metadata_path = cfg.FUSED_DATA_DIR / "M2_metadata.csv"

    if not features_path.exists() or not metadata_path.exists():
        from .data_fusion import build_fused_dataset

        build_fused_dataset()

    features = pd.read_csv(features_path)
    meta = pd.read_csv(metadata_path)

    if features.columns[0] != cfg.ID_COL:
        raise ValueError("La première colonne M2 doit être subject_id.")
    if features[cfg.ID_COL].duplicated().any():
        raise ValueError("subject_id contient des doublons.")

    from src.evaluation.evaluate import (
        assert_no_test_leakage,
        leave_site_out,
    )

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = _candidate_list()

    if not candidates:
        raise RuntimeError("Aucune configuration candidate disponible.")

    summary_rows = []
    site_rows = []
    prediction_frames = []
    error_rows = []

    for index, spec in enumerate(candidates, start=1):
        candidate = spec["candidate"]
        algorithm = spec["algorithm"]
        params = spec["params"]

        print(
            f"\n[{index}/{len(candidates)}] {candidate} : {params}",
            flush=True,
        )

        try:
            result = leave_site_out(
                features_csv=str(features_path),
                master_csv=str(metadata_path),
                folds_csv=str(metadata_path),
                estimator=spec["estimator"],
                combat=False,
                n_bootstrap=N_BOOTSTRAP_PAR_CONFIGURATION,
                seed=cfg.RANDOM_STATE,
                collect_audit=True,
            )
            assert_no_test_leakage(result)

            predictions = result["predictions"].copy()
            metrics, y_pred = _metrics(
                predictions["y_true"].to_numpy(),
                predictions["y_score"].to_numpy(),
            )
            predictions["y_pred"] = y_pred
            predictions["candidate"] = candidate
            predictions["algorithm"] = algorithm
            prediction_frames.append(predictions)

            site_auc = result["per_site"]["auc"].dropna()
            summary_rows.append(
                {
                    "candidate": candidate,
                    "algorithm": algorithm,
                    "params": json.dumps(params, sort_keys=True),
                    **metrics,
                    "mean_site_auc": float(site_auc.mean()),
                    "median_site_auc": float(site_auc.median()),
                    "roc_auc_ci_95_low": float(result["ci_low"]),
                    "roc_auc_ci_95_high": float(result["ci_high"]),
                    "audit": "OK",
                }
            )

            for site, group in predictions.groupby("site", sort=True):
                site_metrics, _ = _metrics(
                    group["y_true"].to_numpy(),
                    group["y_score"].to_numpy(),
                )
                site_rows.append(
                    {
                        "candidate": candidate,
                        "algorithm": algorithm,
                        "site": site,
                        "n_subjects": int(len(group)),
                        **site_metrics,
                    }
                )

            print(
                f"  AUC={metrics['roc_auc']:.4f} | "
                f"AUC moyenne/sites={site_auc.mean():.4f} | "
                f"balanced accuracy={metrics['balanced_accuracy']:.4f} | "
                f"rappel TSA={metrics['recall_sensitivity_TSA']:.4f}",
                flush=True,
            )

        except Exception as exc:
            print(f"  ERREUR : {exc}", flush=True)
            error_rows.append(
                {
                    "candidate": candidate,
                    "algorithm": algorithm,
                    "params": json.dumps(params, sort_keys=True),
                    "error": str(exc),
                }
            )

    if not summary_rows:
        raise RuntimeError("Aucune configuration n'a terminé l'évaluation.")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["roc_auc", "balanced_accuracy", "f1_TSA"],
        ascending=False,
    ).reset_index(drop=True)

    summary_path = cfg.OUTPUT_DIR / "M2_hyperparameter_summary.csv"
    by_algorithm_path = (
        cfg.OUTPUT_DIR / "M2_hyperparameter_best_by_algorithm.csv"
    )
    per_site_path = cfg.OUTPUT_DIR / "M2_hyperparameter_per_site.csv"
    predictions_path = cfg.OUTPUT_DIR / "M2_hyperparameter_predictions.csv"

    summary.to_csv(summary_path, index=False)

    best_by_algorithm = (
        summary.sort_values(
            ["roc_auc", "balanced_accuracy", "f1_TSA"],
            ascending=False,
        )
        .groupby("algorithm", as_index=False)
        .head(1)
        .sort_values("roc_auc", ascending=False)
    )
    best_by_algorithm.to_csv(by_algorithm_path, index=False)
    pd.DataFrame(site_rows).to_csv(per_site_path, index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        predictions_path, index=False
    )

    if error_rows:
        pd.DataFrame(error_rows).to_csv(
            cfg.OUTPUT_DIR / "M2_hyperparameter_errors.csv",
            index=False,
        )

    # Réentraîne le meilleur réglage sur les 856 sujets pour sauvegarde.
    best = summary.iloc[0]
    best_candidate = str(best["candidate"])
    best_spec = next(
        spec for spec in candidates if spec["candidate"] == best_candidate
    )

    labelled = features.merge(
        meta[[cfg.ID_COL, cfg.TARGET_COL]],
        on=cfg.ID_COL,
        how="inner",
        validate="one_to_one",
    )
    if len(labelled) != len(features):
        raise ValueError("Les sujets des caractéristiques et du diagnostic diffèrent.")

    feature_columns = [c for c in features.columns if c != cfg.ID_COL]
    X_all = labelled[feature_columns].to_numpy(dtype=float)
    y_all = labelled[cfg.TARGET_COL].to_numpy(dtype=int)

    final_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clone(best_spec["estimator"])),
        ]
    )
    final_pipeline.fit(X_all, y_all)

    model_path = cfg.OUTPUT_DIR / "M2_best_tuned_model.joblib"
    joblib.dump(final_pipeline, model_path)

    best_metadata = {
        "best_candidate": best_candidate,
        "algorithm": best_spec["algorithm"],
        "parameters": best_spec["params"],
        "selection_rule": (
            "AUC ROC poolée, puis balanced accuracy et F1 TSA"
        ),
        "validation": "18 plis leave-one-site-out",
        "n_subjects": int(len(labelled)),
        "n_sites": int(meta[cfg.SITE_COL].nunique()),
        "n_features": int(len(feature_columns)),
        "oof_auc_exploratory": float(best["roc_auc"]),
        "oof_balanced_accuracy": float(best["balanced_accuracy"]),
        "oof_sensitivity_TSA": float(best["recall_sensitivity_TSA"]),
        "oof_specificity_control": float(best["specificity_control"]),
        "model_file": model_path.name,
        "warning": (
            "Le meilleur réglage est choisi parmi les scores LOSO affichés. "
            "Son score est exploratoire ; une validation imbriquée est "
            "nécessaire pour une estimation finale non biaisée."
        ),
    }
    metadata_path = cfg.OUTPUT_DIR / "M2_best_tuned_model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(best_metadata, file, indent=2, ensure_ascii=False)

    show = [
        "candidate",
        "algorithm",
        "roc_auc",
        "mean_site_auc",
        "balanced_accuracy",
        "recall_sensitivity_TSA",
        "specificity_control",
        "f1_TSA",
    ]
    print("\n=== Classement des configurations M2 ===")
    print(
        summary[show].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nMeilleure configuration : {best_candidate}")
    print(f"Paramètres : {best_spec['params']}")
    print(f"Modèle réentraîné sur tous les sujets : {model_path}")
    print(f"Classement complet : {summary_path}")
    print(f"Meilleure configuration par algorithme : {by_algorithm_path}")
    print(f"Résultats par site : {per_site_path}")
    print(f"Prédictions LOSO : {predictions_path}")

    return {
        "summary": summary,
        "best_by_algorithm": best_by_algorithm,
        "best_candidate": best_candidate,
        "best_model_path": model_path,
    }


if __name__ == "__main__":
    run_hyperparameter_search()