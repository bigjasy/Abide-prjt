from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

from preprocessing_m0 import load_m0_dataset
from feature_engineering_m0 import build_m0_features
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from mlp_model import MLPDropoutClassifier

RANDOM_STATE = 42


def make_models():
    models = {
        "svm": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                C=1.0, kernel="rbf", probability=True,
                class_weight="balanced", random_state=RANDOM_STATE
            ))
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=1, max_depth=3,
                class_weight="balanced", random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                max_iter=5000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "mlp": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                    hidden_layer_sizes=(16, 8),
                    activation="relu",
                    solver="adam",
                    alpha=0.01,
                    batch_size=32,
                    learning_rate_init=0.001,
                    max_iter=1000,
                    early_stopping=False,
                    random_state=RANDOM_STATE
                 ))
            ]),

        "mlp_dropout": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", MLPDropoutClassifier(
                hidden_layers=(16, 8),
                dropout=0.2,
                learning_rate=0.001,
                weight_decay=0.001,
                batch_size=32,
                epochs=200,
                random_state=RANDOM_STATE
            ))
        ]),


    }

    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", XGBClassifier(
                n_estimators=500, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                objective="binary:logistic", eval_metric="logloss",
                random_state=RANDOM_STATE, n_jobs=-1
            ))
        ])
    except ImportError:
        warnings.warn("XGBoost n'est pas installé : modèle ignoré.")

    return models


def calculate_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": (
            float(roc_auc_score(y_true, y_prob))
            if len(np.unique(y_true)) == 2 else None
        )
    }


def save_confusion_matrix(y_true, y_pred, output_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Témoin (0)", "TSA (1)"]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_m0(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    output_dir = root / "results" / "M0"
    confusion_dir = output_dir / "confusion_matrices"
    best_dir = output_dir / "best_model"
    confusion_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    data = load_m0_dataset(root)
    y = data["label"].astype(int)
    folds = sorted(data["fold"].unique())

    if len(folds) != 18:
        warnings.warn(
            f"folds.csv contient {len(folds)} folds au lieu des 18 attendus."
        )

    models = make_models()
    if not models:
        raise RuntimeError("Aucun modèle disponible. Vérifiez les dépendances.")

    feature_sets = {
        "original": build_m0_features(data, engineered=False),
        "engineered": build_m0_features(data, engineered=True),
    }

    results = []

    for feature_name, X in feature_sets.items():
        for algorithm, base_estimator in models.items():
            run_name = f"{feature_name}_{algorithm}"
            print(f"\n===== {run_name} =====")

            oof_true = []
            oof_pred = []
            oof_prob = []

            for fold in folds:
                test_mask = data["fold"].eq(fold)
                train_mask = ~test_mask

                X_train, X_test = X.loc[train_mask], X.loc[test_mask]
                y_train, y_test = y.loc[train_mask], y.loc[test_mask]

                if y_train.nunique() != 2:
                    raise ValueError(
                        f"Fold {fold}: le jeu d'entraînement ne contient pas les deux classes."
                    )

                estimator = clone(base_estimator)

                # Le ratio est calculé uniquement sur le train du fold.
                if algorithm == "xgboost":
                    n0 = int((y_train == 0).sum())
                    n1 = int((y_train == 1).sum())
                    estimator.named_steps["classifier"].set_params(
                        scale_pos_weight=n0 / max(n1, 1)
                    )

                estimator.fit(X_train, y_train)
                prediction = estimator.predict(X_test)
                probability = estimator.predict_proba(X_test)[:, 1]

                oof_true.extend(y_test.tolist())
                oof_pred.extend(prediction.tolist())
                oof_prob.extend(probability.tolist())

            # Évaluation globale sur les prédictions hors-échantillon LOSO.
            metrics = calculate_metrics(oof_true, oof_pred, oof_prob)
            results.append({
                "feature_set": feature_name,
                "algorithm": algorithm,
                **metrics
            })

            # Une matrice PNG par combinaison modèle/features.
            save_confusion_matrix(
                oof_true,
                oof_pred,
                confusion_dir / f"{run_name}_confusion_matrix.png",
                f"M0 {feature_name} - {algorithm} (LOSO)"
            )

            print(
                "Accuracy={accuracy:.4f} | Precision={precision:.4f} | "
                "Recall={recall:.4f} | F1={f1_score:.4f} | AUC={auc}".format(
                    **metrics,
                    auc=(f"{metrics['auc_roc']:.4f}"
                         if metrics["auc_roc"] is not None else "N/A")
                )
            )

    # Classement réalisé en mémoire : AUC principale, F1 en second critère.
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        ["auc_roc", "f1_score"], ascending=False, na_position="last"
    ).reset_index(drop=True)

    print("\n===== COMPARAISON DES CONFIGURATIONS (affichée, non sauvegardée) =====")
    print(results_df.to_string(index=False))

    best = results_df.iloc[0]
    best_feature_set = str(best["feature_set"])
    best_algorithm = str(best["algorithm"])
    best_name = f"{best_feature_set}_{best_algorithm}"

 
    final_X = feature_sets[best_feature_set]
    final_model = clone(models[best_algorithm])

    if best_algorithm == "xgboost":
        n0 = int((y == 0).sum())
        n1 = int((y == 1).sum())
        final_model.named_steps["classifier"].set_params(
            scale_pos_weight=n0 / max(n1, 1)
        )

    final_model.fit(final_X, y)

    model_path = best_dir / "best_model_full_data.joblib"
    joblib.dump(final_model, model_path)

    best_info = {
        "selected_configuration": best_name,
        "selected_feature_set": best_feature_set,
        "selected_algorithm": best_algorithm,
        "selection_rule": (
            "AUC-ROC calculée sur les prédictions out-of-fold LOSO ; "
            "F1-score utilisé comme critère secondaire."
        ),
        "validation": "Leave-One-Site-Out avec les folds fournis dans folds.csv",
        "number_of_folds": int(len(folds)),
        "features_original": ["age", "sex", "fiq"],
        "features_engineered_used": list(final_X.columns),
        "target": {"column": "label", "0": "Témoin", "1": "TSA"},
        "loso_metrics": {
            key: (None if pd.isna(value) else float(value))
            for key, value in best.to_dict().items()
            if key not in {"feature_set", "algorithm"}
        },
        "saved_model": str(model_path.relative_to(root)),
        "note": (
            "Le fichier joblib est réentraîné sur tous les sujets. "
            "Pour rapporter les performances, utiliser les métriques LOSO "
            "ci-dessus, et non les performances sur les données d'entraînement."
        )
    }

    info_path = best_dir / "best_model_info.json"
    with open(info_path, "w", encoding="utf-8") as file:
        json.dump(best_info, file, ensure_ascii=False, indent=4)

    print(f"\nMeilleure configuration : {best_name}")
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Informations sauvegardées : {info_path}")
    print(f"Matrices de confusion : {confusion_dir}")

    return results_df


if __name__ == "__main__":
    run_m0()
