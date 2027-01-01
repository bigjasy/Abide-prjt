"""Recherche d'hyperparamètres et sauvegarde des résultats M4."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.fusion.M4 import config_m4 as cfg
from src.fusion.M4.evaluation_m4 import calculate_metrics, evaluate_candidates
from src.fusion.M4.model_m4 import build_m4_candidates
from src.fusion.M4.preprocessing_m4 import make_final_pipeline


def run_hyperparameter_search() -> dict:
    if not cfg.M4_FEATURES_FILE.is_file() or not cfg.M4_METADATA_FILE.is_file():
        raise FileNotFoundError("Dataset M4 absent. Lance d'abord run_m4.py.")

    metadata = pd.read_csv(cfg.M4_METADATA_FILE, dtype={cfg.ID_COL: "string"})
    if metadata[cfg.ID_COL].duplicated().any():
        raise ValueError("Identifiants en double dans les métadonnées M4.")

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = build_m4_candidates()
    print(
        f"[M4] Évaluation mutualisée de {len(candidates)} configurations "
        f"sur les plis LOSO.",
        flush=True,
    )
    results, evaluation_errors = evaluate_candidates(candidates)
    summaries = []
    site_rows = []
    prediction_frames = []
    errors = [
        {
            "candidate": spec["candidate"],
            "algorithm": spec["algorithm"],
            "params": json.dumps(spec["params"], sort_keys=True),
            "error": evaluation_errors[spec["candidate"]],
        }
        for spec in candidates
        if spec["candidate"] in evaluation_errors
    ]

    for spec in candidates:
        result = results.get(spec["candidate"])
        if result is None:
            continue
        predictions = result["predictions"].copy()
        metrics, y_pred = calculate_metrics(
            predictions["y_true"].to_numpy(), predictions["y_score"].to_numpy()
        )
        predictions["y_pred"] = y_pred
        predictions["candidate"] = spec["candidate"]
        predictions["algorithm"] = spec["algorithm"]
        prediction_frames.append(predictions)

        site_aucs = result["per_site"]["auc"].dropna()
        summaries.append(
            {
                "candidate": spec["candidate"],
                "algorithm": spec["algorithm"],
                "params": json.dumps(spec["params"], sort_keys=True),
                **metrics,
                "mean_site_auc": float(site_aucs.mean()),
                "median_site_auc": float(site_aucs.median()),
                "roc_auc_ci_95_low": float(result["ci_low"]),
                "roc_auc_ci_95_high": float(result["ci_high"]),
                "audit": "OK",
            }
        )

        for site, group in predictions.groupby("site", sort=True):
            site_metrics, _ = calculate_metrics(
                group["y_true"].to_numpy(), group["y_score"].to_numpy()
            )
            site_rows.append(
                {
                    "candidate": spec["candidate"],
                    "algorithm": spec["algorithm"],
                    "site": site,
                    "n_subjects": int(len(group)),
                    **site_metrics,
                }
            )

    if not summaries:
        raise RuntimeError("Aucune configuration M4 n'a terminé l'évaluation.")

    summary = pd.DataFrame(summaries).sort_values(
        ["roc_auc", "balanced_accuracy", "f1_TSA"], ascending=False
    ).reset_index(drop=True)
    summary.to_csv(cfg.RESULTS_DIR / "M4_hyperparameter_summary.csv", index=False)
    pd.DataFrame(site_rows).to_csv(
        cfg.RESULTS_DIR / "M4_hyperparameter_per_site.csv", index=False
    )

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    all_predictions.to_csv(
        cfg.RESULTS_DIR / "M4_hyperparameter_predictions.csv", index=False
    )

    best_by_algorithm = (
        summary.sort_values(
            ["roc_auc", "balanced_accuracy", "f1_TSA"], ascending=False
        )
        .groupby("algorithm", as_index=False)
        .head(1)
        .sort_values("roc_auc", ascending=False)
    )
    best_by_algorithm.to_csv(
        cfg.RESULTS_DIR / "M4_hyperparameter_best_by_algorithm.csv", index=False
    )
    if errors:
        pd.DataFrame(errors).to_csv(
            cfg.RESULTS_DIR / "M4_hyperparameter_errors.csv", index=False
        )

    best = summary.iloc[0]
    best_name = str(best["candidate"])
    best_spec = next(item for item in candidates if item["candidate"] == best_name)
    features = pd.read_csv(cfg.M4_FEATURES_FILE, dtype={cfg.ID_COL: "string"})
    if features[cfg.ID_COL].duplicated().any():
        raise ValueError("Identifiants en double dans les caractéristiques M4.")
    if set(features[cfg.ID_COL]) != set(metadata[cfg.ID_COL]):
        raise ValueError("Les sujets M4 et les métadonnées ne sont pas alignés.")
    labelled = features.merge(
        metadata[[cfg.ID_COL, cfg.LABEL_COL]],
        on=cfg.ID_COL,
        how="inner",
        validate="one_to_one",
    )
    feature_columns = [column for column in features.columns if column != cfg.ID_COL]
    final_model = make_final_pipeline(clone(best_spec["estimator"]))
    final_model.fit(
        labelled[feature_columns].to_numpy(dtype=float),
        labelled[cfg.LABEL_COL].to_numpy(dtype=int),
    )

    model_path = cfg.RESULTS_DIR / "M4_best_tuned_model.joblib"
    joblib.dump(final_model, model_path)
    all_predictions.loc[
        all_predictions["candidate"] == best_name
    ].to_csv(cfg.RESULTS_DIR / "M4_best_loso_predictions.csv", index=False)

    model_metadata = {
        "best_candidate": best_name,
        "algorithm": best_spec["algorithm"],
        "parameters": best_spec["params"],
        "selection_rule": "AUC ROC poolée, puis balanced accuracy et F1 TSA",
        "validation": "18 plis leave-one-site-out",
        "n_subjects": int(len(labelled)),
        "n_sites": int(metadata[cfg.SITE_COL].nunique()),
        "n_features": int(len(feature_columns)),
        "pooled_roc_auc_exploratory": float(best["roc_auc"]),
        "roc_auc_ci_95_low": float(best["roc_auc_ci_95_low"]),
        "roc_auc_ci_95_high": float(best["roc_auc_ci_95_high"]),
        "model_file": model_path.name,
        "warning": (
            "Le gagnant est choisi sur les scores LOSO présentés. "
            "Une validation imbriquée est nécessaire pour une estimation finale non biaisée."
        ),
    }
    with (cfg.RESULTS_DIR / "M4_best_tuned_model_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(model_metadata, file, indent=2, ensure_ascii=False)

    display_columns = [
        "candidate",
        "algorithm",
        "roc_auc",
        "mean_site_auc",
        "balanced_accuracy",
        "recall_sensitivity_TSA",
        "specificity_control",
        "f1_TSA",
    ]
    print("\n=== Classement des configurations M4 ===")
    print(
        summary[display_columns].to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(f"\nMeilleure configuration : {best_name}")
    print(f"Modèle entraîné sur tous les sujets : {model_path}")
    print(f"Résultats : {cfg.RESULTS_DIR}")

    return {
        "summary": summary,
        "best_by_algorithm": best_by_algorithm,
        "best_candidate": best_name,
        "best_model_path": model_path,
    }
