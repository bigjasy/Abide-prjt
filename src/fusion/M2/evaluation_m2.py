"""Benchmark LOSO des modèles M2."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config_m2 as cfg
from .model_m2 import build_m2_models


def _calculate_metrics(y_true, y_score):
    """Calcule les métriques avec le même seuil 0,5 pour chaque modèle."""

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_TSA": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_sensitivity_TSA": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "specificity_control": float(specificity),
        "f1_TSA": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, y_pred


def run_m2_evaluation():
    features_path = cfg.FUSED_DATA_DIR / "M2_early_fusion_features.csv"
    metadata_path = cfg.FUSED_DATA_DIR / "M2_metadata.csv"

    if not features_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Dataset M2 absent. Lance d'abord run_m2.py.")

    features = pd.read_csv(features_path)
    meta = pd.read_csv(metadata_path)

    if features.columns[0] != cfg.ID_COL:
        raise ValueError("La première colonne du fichier M2 doit être subject_id.")
    if features[cfg.ID_COL].duplicated().any():
        raise ValueError("subject_id contient des doublons dans les caractéristiques.")

    master = meta[[cfg.ID_COL, cfg.TARGET_COL]].copy()
    folds = meta[[cfg.ID_COL, cfg.SITE_COL, cfg.FOLD_COL]].copy()

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fichiers temporaires propres au benchmark : les anciens résultats M2
    # ne sont pas écrasés.
    master_path = cfg.OUTPUT_DIR / "M2_benchmark_master.csv"
    folds_path = cfg.OUTPUT_DIR / "M2_benchmark_folds.csv"
    master.to_csv(master_path, index=False)
    folds.to_csv(folds_path, index=False)

    from src.evaluation.evaluate import (
        assert_no_test_leakage,
        leave_site_out,
    )

    models = build_m2_models()
    if not models:
        raise RuntimeError("Aucun modèle disponible.")

    summary_rows = []
    site_rows = []
    prediction_frames = []
    error_rows = []

    for index, (model_name, estimator) in enumerate(models.items(), start=1):
        print(f"\n[{index}/{len(models)}] Évaluation : {model_name}", flush=True)

        try:
            result = leave_site_out(
                features_csv=str(features_path),
                master_csv=str(master_path),
                folds_csv=str(folds_path),
                estimator=estimator,
                combat=False,
                n_bootstrap=cfg.N_BOOTSTRAP,
                seed=cfg.RANDOM_STATE,
                collect_audit=True,
            )
            assert_no_test_leakage(result)

            predictions = result["predictions"].copy()
            metrics, y_pred = _calculate_metrics(
                predictions["y_true"].to_numpy(),
                predictions["y_score"].to_numpy(),
            )
            predictions["y_pred"] = y_pred
            predictions["model"] = model_name
            prediction_frames.append(predictions)

            summary_rows.append(
                {
                    "model": model_name,
                    "n_subjects": int(len(predictions)),
                    "n_sites": int(predictions["site"].nunique()),
                    **metrics,
                    "roc_auc_ci_95_low": float(result["ci_low"]),
                    "roc_auc_ci_95_high": float(result["ci_high"]),
                    "audit": "OK",
                }
            )

            for site, group in predictions.groupby("site", sort=True):
                site_metrics, _ = _calculate_metrics(
                    group["y_true"].to_numpy(),
                    group["y_score"].to_numpy(),
                )
                site_rows.append(
                    {
                        "model": model_name,
                        "site": site,
                        "n_subjects": int(len(group)),
                        **site_metrics,
                    }
                )

            print(
                f"  AUC={metrics['roc_auc']:.4f} | "
                f"balanced accuracy={metrics['balanced_accuracy']:.4f} | "
                f"rappel TSA={metrics['recall_sensitivity_TSA']:.4f}",
                flush=True,
            )

        except Exception as exc:
            print(f"  ERREUR pour {model_name} : {exc}", flush=True)
            error_rows.append({"model": model_name, "error": str(exc)})

    if not summary_rows:
        raise RuntimeError("Aucun modèle n'a terminé son évaluation.")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["roc_auc", "balanced_accuracy", "f1_TSA"],
        ascending=False,
    ).reset_index(drop=True)

    summary_path = cfg.OUTPUT_DIR / "M2_benchmark_summary.csv"
    sites_path = cfg.OUTPUT_DIR / "M2_benchmark_per_site.csv"
    predictions_path = cfg.OUTPUT_DIR / "M2_benchmark_predictions.csv"
    json_path = cfg.OUTPUT_DIR / "M2_benchmark_summary.json"

    summary.to_csv(summary_path, index=False)
    pd.DataFrame(site_rows).to_csv(sites_path, index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        predictions_path, index=False
    )

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(json.loads(summary.to_json(orient="records")), file, indent=2)

    if error_rows:
        pd.DataFrame(error_rows).to_csv(
            cfg.OUTPUT_DIR / "M2_benchmark_errors.csv",
            index=False,
        )

    # Le classement ci-dessus sert à sélectionner le candidat à réentraîner.
    # Son score LOSO est exploratoire, car il a servi à choisir le gagnant.
    best = summary.iloc[0]
    best_name = str(best["model"])
    model_registry = build_m2_models()

    labelled = features.merge(
        meta[[cfg.ID_COL, cfg.TARGET_COL]],
        on=cfg.ID_COL,
        how="inner",
        validate="one_to_one",
    )
    if len(labelled) != len(features):
        raise ValueError("Les sujets des caractéristiques et des étiquettes diffèrent.")

    feature_columns = [c for c in features.columns if c != cfg.ID_COL]
    X_all = labelled[feature_columns].to_numpy(dtype=float)
    y_all = labelled[cfg.TARGET_COL].to_numpy(dtype=int)

    final_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clone(model_registry[best_name])),
        ]
    )
    final_pipeline.fit(X_all, y_all)

    model_path = cfg.OUTPUT_DIR / "M2_best_model.joblib"
    joblib.dump(final_pipeline, model_path)

    best_metadata = {
        "selected_model": best_name,
        "selection_rule": "AUC ROC poolée, puis balanced accuracy et F1 TSA",
        "validation": "18 plis leave-one-site-out",
        "n_subjects": int(len(labelled)),
        "n_sites": int(meta[cfg.SITE_COL].nunique()),
        "n_features": int(len(feature_columns)),
        "best_model_file": model_path.name,
        "oof_metrics_exploratory": {
            key: float(best[key])
            for key in [
                "roc_auc",
                "roc_auc_ci_95_low",
                "roc_auc_ci_95_high",
                "balanced_accuracy",
                "recall_sensitivity_TSA",
                "specificity_control",
                "f1_TSA",
            ]
        },
        "warning": (
            "Le modèle a été choisi à partir de ces mêmes scores LOSO. "
            "Pour une estimation finale non biaisée, faire une validation imbriquée."
        ),
    }
    metadata_path = cfg.OUTPUT_DIR / "M2_best_model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(best_metadata, file, indent=2, ensure_ascii=False)

    display_columns = [
        "model",
        "roc_auc",
        "roc_auc_ci_95_low",
        "roc_auc_ci_95_high",
        "balanced_accuracy",
        "recall_sensitivity_TSA",
        "specificity_control",
        "f1_TSA",
    ]

    print("\n=== Classement M2 (AUC décroissante) ===")
    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nMeilleur candidat : {best_name}")
    print(f"Modèle réentraîné sur tous les sujets : {model_path}")
    print(f"Résumé : {summary_path}")
    print(f"Résultats par site : {sites_path}")
    print(f"Prédictions LOSO : {predictions_path}")
    print("Audit anti-fuite : OK pour tous les modèles terminés.")

    return {
        "summary": summary,
        "per_site": pd.DataFrame(site_rows),
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "best_model": best_name,
        "best_model_path": model_path,
    }