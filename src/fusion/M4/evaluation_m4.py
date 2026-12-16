"""Évaluation M4 avec les plis leave-one-site-out communs au projet."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest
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

from src.evaluation.evaluate import assert_no_test_leakage
from src.fusion.M4 import config_m4 as cfg


def calculate_metrics(y_true, y_score) -> tuple[dict, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    auc = (
        float(roc_auc_score(y_true, y_score))
        if np.unique(y_true).size == 2
        else float("nan")
    )
    return (
        {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_TSA": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall_sensitivity_TSA": float(
                recall_score(y_true, y_pred, zero_division=0)
            ),
            "specificity_control": float(specificity),
            "f1_TSA": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": auc,
            "pr_auc": float(average_precision_score(y_true, y_score)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        y_pred,
    )


def _positive_scores(estimator, X: np.ndarray) -> np.ndarray:
    probabilities = estimator.predict_proba(X)
    positive_class = list(estimator.classes_).index(1)
    return probabilities[:, positive_class]


def _bootstrap_auc(y_true, y_score) -> tuple[float, float, int]:
    if cfg.N_BOOTSTRAP <= 0:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    aucs = []
    for _ in range(cfg.N_BOOTSTRAP):
        chosen = rng.integers(0, len(y_true), size=len(y_true))
        if np.unique(y_true[chosen]).size == 2:
            aucs.append(roc_auc_score(y_true[chosen], y_score[chosen]))
    if not aucs:
        return float("nan"), float("nan"), 0
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high), len(aucs)


def evaluate_candidates(candidates: list[dict]) -> tuple[dict, dict]:
    """Évalue tous les candidats en mutualisant l'imputation et l'échelle de chaque pli.

    Chaque site reste entièrement tenu à l'écart. Les sélecteurs sont ajustés
    sur le train du pli et mis en cache par nombre de variables sélectionnées.
    Cela conserve le protocole LOSO tout en évitant de recalculer 20 fois les
    mêmes transformations coûteuses de la matrice M4.
    """

    features = pd.read_csv(cfg.M4_FEATURES_FILE, dtype={cfg.ID_COL: "string"})
    metadata = pd.read_csv(cfg.M4_METADATA_FILE, dtype={cfg.ID_COL: "string"})
    if features[cfg.ID_COL].duplicated().any() or metadata[cfg.ID_COL].duplicated().any():
        raise ValueError("Identifiants en double dans M4.")
    feature_ids = set(features[cfg.ID_COL])
    n_feature_rows = len(features)

    table = features.merge(
        metadata[[cfg.ID_COL, cfg.LABEL_COL, cfg.SITE_COL, cfg.FOLD_COL]],
        on=cfg.ID_COL,
        how="inner",
        validate="one_to_one",
    )
    if len(table) != n_feature_rows or feature_ids != set(metadata[cfg.ID_COL]):
        raise ValueError("Les caractéristiques M4 et les métadonnées ne sont pas alignées.")
    del features
    table = table.sort_values([cfg.FOLD_COL, cfg.ID_COL], kind="mergesort").reset_index(drop=True)
    feature_names = [
        column for column in table.columns
        if column not in {cfg.ID_COL, cfg.LABEL_COL, cfg.SITE_COL, cfg.FOLD_COL}
    ]
    y_all = table[cfg.LABEL_COL].to_numpy(dtype=int)

    states = {
        spec["candidate"]: {"predictions": [], "audits": []}
        for spec in candidates
    }
    errors = {}

    folds = (
        table[[cfg.FOLD_COL, cfg.SITE_COL]]
        .drop_duplicates()
        .sort_values(cfg.FOLD_COL)
    )
    for fold, site in folds.itertuples(index=False, name=None):
        test_mask = table[cfg.SITE_COL].eq(site).to_numpy()
        train_mask = ~test_mask
        if not test_mask.any() or not train_mask.any():
            raise ValueError(f"Pli invalide pour le site {site}.")

        train_ids = table.loc[train_mask, cfg.ID_COL].astype(str).tolist()
        test_ids = table.loc[test_mask, cfg.ID_COL].astype(str).tolist()
        if set(train_ids) & set(test_ids):
            raise RuntimeError(f"Fuite de sujets au site tenu à l'écart {site}.")

        X_train = table.loc[train_mask, feature_names].to_numpy(dtype=float)
        X_test = table.loc[test_mask, feature_names].to_numpy(dtype=float)
        y_train = y_all[train_mask]
        y_test = y_all[test_mask]
        if np.unique(y_train).size < 2:
            raise ValueError(f"Le train du site {site} ne contient qu'une classe.")

        imputer = SimpleImputer(strategy="median")
        X_train_i = imputer.fit_transform(X_train)
        X_test_i = imputer.transform(X_test)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train_i)
        X_test_s = scaler.transform(X_test_i)

        # Plusieurs candidats emploient les mêmes valeurs de k : chaque
        # sélection est calculée une fois pour le pli et réutilisée.
        selector_cache = {}
        for spec in candidates:
            name = spec["candidate"]
            if name in errors:
                continue
            estimator = spec["estimator"]
            try:
                if isinstance(estimator, Pipeline) and "select" in estimator.named_steps:
                    selector_template = estimator.named_steps["select"]
                    if not isinstance(selector_template, SelectKBest):
                        raise TypeError("Le sélecteur M4 doit être SelectKBest.")
                    k = selector_template.k
                    if k not in selector_cache:
                        selector = clone(selector_template)
                        selector.fit(X_train_s, y_train)
                        selector_cache[k] = (
                            selector.transform(X_train_s),
                            selector.transform(X_test_s),
                        )
                    X_fit, X_eval = selector_cache[k]
                    classifier = clone(estimator.named_steps["classifier"])
                    classifier.fit(X_fit, y_train)
                    selection_fit_ids = train_ids
                else:
                    classifier = clone(estimator)
                    classifier.fit(X_train_s, y_train)
                    X_eval = X_test_s
                    selection_fit_ids = []

                scores = _positive_scores(classifier, X_eval)
                fold_predictions = pd.DataFrame(
                    {
                        "subject_id": test_ids,
                        "site": str(site),
                        "fold": int(fold),
                        "y_true": y_test.astype(int),
                        "y_score": scores,
                    }
                )
                states[name]["predictions"].append(fold_predictions)
                states[name]["audits"].append(
                    {
                        "fold": int(fold),
                        "test_site": str(site),
                        "train_ids": train_ids,
                        "test_ids": test_ids,
                        # Les contrôles anti-fuite portent sur les IDs de fit.
                        # Ne pas dupliquer les 20 000 médianes dans chaque audit.
                        "imputer_statistics": [],
                        "n_samples_scaler": int(scaler.n_samples_seen_),
                        "combat_sites": [],
                        "fit_ids": {
                            "imputer": train_ids,
                            "scaler": train_ids,
                            "feature_selection": selection_fit_ids,
                            "classifier": train_ids,
                        },
                    }
                )
            except Exception as exc:
                errors[name] = str(exc)
                states[name]["predictions"].clear()
                states[name]["audits"].clear()

    results = {}
    for spec in candidates:
        name = spec["candidate"]
        if name in errors:
            continue
        predicted = pd.concat(states[name]["predictions"], ignore_index=True)
        if predicted["subject_id"].duplicated().any() or len(predicted) != len(table):
            errors[name] = "Chaque sujet doit recevoir exactement une prédiction LOSO."
            continue

        pooled_auc = float(roc_auc_score(predicted["y_true"], predicted["y_score"]))
        ci_low, ci_high, n_bootstrap = _bootstrap_auc(
            predicted["y_true"].to_numpy(), predicted["y_score"].to_numpy()
        )
        site_rows = []
        for site_name, group in predicted.groupby("site", sort=True):
            y_site = group["y_true"].to_numpy(dtype=int)
            site_auc = (
                float(roc_auc_score(y_site, group["y_score"].to_numpy()))
                if np.unique(y_site).size == 2
                else float("nan")
            )
            site_rows.append(
                {
                    "site": site_name,
                    "fold": int(group["fold"].iloc[0]),
                    "n": int(len(group)),
                    "n_asd": int((y_site == 1).sum()),
                    "n_control": int((y_site == 0).sum()),
                    "auc": site_auc,
                }
            )

        result = {
            "per_site": pd.DataFrame(site_rows),
            "pooled_auc": pooled_auc,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_bootstrap": n_bootstrap,
            "predictions": predicted,
            "audits": states[name]["audits"],
            "combat": False,
            "n_subjects": int(len(predicted)),
        }
        assert_no_test_leakage(result)
        results[name] = result
        print(f"[M4] {name} : AUC={pooled_auc:.4f}", flush=True)

    return results, errors
