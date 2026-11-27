"""Évaluation leave-site-out partagée par les rôles 1 et 5.

Pour chaque site : on entraîne sur les autres sites, on teste sur ce site.
Dans le pli d'entraînement seulement : imputation médiane, standardisation,
puis ComBat (neuroHarmonize) si on le demande. Le site de test ne sert
jamais à ajuster ces étapes.

ComBat et un site jamais vu
---------------------------
``harmonizationApply`` renvoie des NaN pour un site absent du modèle.
Estimer l'effet de ce site à partir de ses propres sujets serait un
ajustement sur le test : on ne le fait pas.
À la place, on applique l'effet de site moyen des sites d'entraînement
(moyenne de ``gamma_star`` et de ``delta_star``). Rien n'est estimé
sur le site tenu à l'écart.

Ordre dans le pli : imputation médiane, standardisation, puis ComBat
sur ces valeurs standardisées. Les covariables protégées (âge, sexe)
restent dans leur unité d'origine, après imputation.

Le classifieur par défaut est une régression logistique. Le rôle 5
peut en passer un autre (``estimator=``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

BANNED_FEATURE_PARTS = ("ados", "adi_r", "adi-r", "srs")


def leave_site_out(
    features_csv: str | Path,
    master_csv: str | Path,
    folds_csv: str | Path,
    *,
    combat: bool = False,
    combat_covariates: list[str] | None = None,
    estimator=None,
    n_bootstrap: int = 1000,
    seed: int = 0,
    label_by_subject: dict | None = None,
    collect_audit: bool = True,
) -> dict:
    """Leave-site-out. Retourne les AUC, l'intervalle bootstrap et les audits.

    ``features_csv`` : une ligne par sujet, première colonne ``subject_id``,
    les autres colonnes sont des nombres.
    ``label_by_subject`` remplace le diagnostic (test de permutation).
    L'intervalle de confiance rééchantillonne les prédictions déjà faites.
    Il ne ré-entraîne pas le modèle.
    """
    if estimator is None:
        estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    table = _load(features_csv, master_csv, folds_csv)
    feature_names = _feature_names(table)
    if label_by_subject is not None:
        y_all = table["subject_id"].map(label_by_subject)
        if y_all.isna().any():
            raise ValueError("label_by_subject ne couvre pas tous les sujets.")
        y_all = y_all.to_numpy(dtype=float)
    else:
        y_all = table["label"].to_numpy(dtype=float)

    covariates = list(combat_covariates or [])
    unknown = [name for name in covariates if name not in feature_names]
    if unknown:
        raise ValueError(f"Covariables ComBat inconnues : {unknown}")

    audits: list[dict] = []
    predictions: list[pd.DataFrame] = []
    per_site_rows: list[dict] = []

    for fold, site in (
        table.loc[:, ["fold", "site"]].drop_duplicates().sort_values("fold").itertuples(index=False)
    ):
        test_mask = table["site"].eq(site).to_numpy()
        train_mask = ~test_mask
        if set(table.loc[test_mask, "subject_id"]) & set(table.loc[train_mask, "subject_id"]):
            raise RuntimeError(f"Fuite : un sujet du site {site} est aussi dans le train.")

        X_train = table.loc[train_mask, feature_names].to_numpy(dtype=float)
        X_test = table.loc[test_mask, feature_names].to_numpy(dtype=float)
        y_train = y_all[train_mask]
        y_test = y_all[test_mask]
        if np.unique(y_train).size < 2:
            raise RuntimeError(f"Le train du site {site} n'a qu'une classe.")

        imputer = SimpleImputer(strategy="median")
        X_train_i = imputer.fit_transform(X_train)
        X_test_i = imputer.transform(X_test)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train_i)
        X_test_s = scaler.transform(X_test_i)

        combat_sites: list[str] = []
        if combat:
            cov_train = X_train_i[:, [feature_names.index(name) for name in covariates]]
            cov_test = X_test_i[:, [feature_names.index(name) for name in covariates]]
            X_train_m, X_test_m, combat_sites = _combat_fit_apply(
                X_train_s,
                table.loc[train_mask, "site"].astype(str).tolist(),
                cov_train,
                covariates,
                X_test_s,
                cov_test,
            )
            if str(site) in set(map(str, combat_sites)):
                raise RuntimeError(f"ComBat a vu le site de test {site}.")
        else:
            X_train_m, X_test_m = X_train_s, X_test_s

        clf = clone(estimator)
        clf.fit(X_train_m, y_train)
        scores = _positive_scores(clf, X_test_m)

        train_ids = table.loc[train_mask, "subject_id"].astype(str).tolist()
        test_ids = table.loc[test_mask, "subject_id"].astype(str).tolist()
        if collect_audit:
            audits.append(
                {
                    "fold": int(fold),
                    "test_site": str(site),
                    "train_ids": train_ids,
                    "test_ids": test_ids,
                    "imputer_statistics": np.asarray(imputer.statistics_, dtype=float).tolist(),
                    "n_samples_scaler": int(scaler.n_samples_seen_),
                    "combat_sites": [str(value) for value in combat_sites],
                    "fit_ids": {
                        "imputer": train_ids,
                        "scaler": train_ids,
                        "combat": train_ids if combat else [],
                        "classifier": train_ids,
                    },
                }
            )

        fold_pred = pd.DataFrame(
            {
                "subject_id": test_ids,
                "site": str(site),
                "fold": int(fold),
                "y_true": y_test.astype(int),
                "y_score": scores,
            }
        )
        predictions.append(fold_pred)
        per_site_rows.append(
            {
                "site": str(site),
                "fold": int(fold),
                "n": int(len(fold_pred)),
                "n_asd": int((fold_pred["y_true"] == 1).sum()),
                "n_control": int((fold_pred["y_true"] == 0).sum()),
                "auc": _safe_auc(fold_pred["y_true"], fold_pred["y_score"]),
            }
        )

    predicted = pd.concat(predictions, ignore_index=True)
    if predicted["subject_id"].duplicated().any():
        raise RuntimeError("Un sujet a été prédit deux fois.")
    pooled = float(roc_auc_score(predicted["y_true"], predicted["y_score"]))
    ci_low, ci_high, n_used = _bootstrap_auc(
        predicted["y_true"].to_numpy(),
        predicted["y_score"].to_numpy(),
        n_bootstrap,
        seed,
    )
    return {
        "per_site": pd.DataFrame(per_site_rows),
        "pooled_auc": pooled,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_bootstrap": n_used,
        "predictions": predicted,
        "audits": audits,
        "combat": combat,
        "n_subjects": int(len(predicted)),
    }


def permuted_label_test(
    features_csv: str | Path,
    master_csv: str | Path,
    folds_csv: str | Path,
    *,
    n_permutations: int = 1000,
    combat: bool = False,
    combat_covariates: list[str] | None = None,
    estimator=None,
    seed: int = 0,
    progress: bool = False,
) -> dict:
    """Rejoue leave-site-out avec des diagnostics mélangés.

    Les sites ne bougent pas : seul ``label`` est permuté.
    p = (1 + nombre de permutations >= AUC observée) / (1 + n_permutations).
    Si aucune permutation n'atteint l'AUC observée, p vaut 1 / (1 + n)
    et c'est seulement une borne : on écrit p ≤ cette valeur.
    """
    observed = leave_site_out(
        features_csv,
        master_csv,
        folds_csv,
        combat=combat,
        combat_covariates=combat_covariates,
        estimator=estimator,
        n_bootstrap=0,
        seed=seed,
        collect_audit=False,
    )
    y_true = observed["predictions"]["y_true"].to_numpy()
    subject_ids = observed["predictions"]["subject_id"].tolist()
    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_permutations, dtype=float)
    for index in range(n_permutations):
        shuffled = rng.permutation(y_true)
        label_by_subject = dict(zip(subject_ids, shuffled))
        result = leave_site_out(
            features_csv,
            master_csv,
            folds_csv,
            combat=combat,
            combat_covariates=combat_covariates,
            estimator=estimator,
            n_bootstrap=0,
            seed=seed,
            label_by_subject=label_by_subject,
            collect_audit=False,
        )
        null_aucs[index] = result["pooled_auc"]
        if progress and (index + 1) % 100 == 0:
            print(f"  permutations : {index + 1}/{n_permutations}", flush=True)
    n_ge = int(np.sum(null_aucs >= observed["pooled_auc"]))
    p_value = (1 + n_ge) / (1 + n_permutations)
    return {
        "pooled_auc": observed["pooled_auc"],
        "null_mean": float(null_aucs.mean()),
        "null_aucs": null_aucs,
        "n_ge": n_ge,
        "p_value": float(p_value),
        "n_permutations": n_permutations,
    }


def assert_no_test_leakage(result: dict) -> None:
    """Lève une erreur si un sujet du site test a servi à un ajustement."""
    if not result["audits"]:
        raise AssertionError("Pas d'audit : relancer avec collect_audit=True.")
    for audit in result["audits"]:
        test_ids = set(audit["test_ids"])
        train_ids = set(audit["train_ids"])
        if test_ids & train_ids:
            raise AssertionError(f"Chevauchement train/test au site {audit['test_site']}.")
        if len(train_ids) != audit["n_samples_scaler"]:
            raise AssertionError("La standardisation n'a pas vu exactement le train.")
        if audit["test_site"] in set(audit["combat_sites"]):
            raise AssertionError(f"ComBat a été ajusté sur {audit['test_site']}.")
        for step, ids in audit["fit_ids"].items():
            overlap = test_ids & set(ids)
            if overlap:
                raise AssertionError(
                    f"{step} a vu {len(overlap)} sujet(s) du site {audit['test_site']}."
                )
        if result["combat"] and not audit["combat_sites"]:
            raise AssertionError("ComBat demandé, mais aucun site d'entraînement enregistré.")
        if not result["combat"] and audit["combat_sites"]:
            raise AssertionError("ComBat a tourné alors qu'il n'était pas demandé.")


def _load(features_csv, master_csv, folds_csv) -> pd.DataFrame:
    features = pd.read_csv(features_csv)
    master = pd.read_csv(master_csv)
    folds = pd.read_csv(folds_csv)
    if features.columns[0] != "subject_id":
        raise ValueError("La première colonne des features doit être subject_id.")
    if features["subject_id"].duplicated().any():
        raise ValueError("subject_id en double dans les features.")
    _reject_banned(features.columns[1:])
    keep_master = master.loc[:, ["subject_id", "label"]]
    keep_folds = folds.loc[:, ["subject_id", "site", "fold"]]
    table = features.merge(keep_master, on="subject_id", how="inner", validate="one_to_one")
    table = table.merge(keep_folds, on="subject_id", how="inner", validate="one_to_one")
    if len(table) != len(features):
        missing = set(features["subject_id"]) - set(table["subject_id"])
        raise ValueError(
            f"{len(missing)} sujets des features ne sont pas dans master_table et folds. "
            f"Exemple : {sorted(map(str, missing))[:3]}"
        )
    table["subject_id"] = table["subject_id"].astype(str)
    return table.sort_values(["fold", "subject_id"], kind="mergesort").reset_index(drop=True)


def _feature_names(table: pd.DataFrame) -> list[str]:
    banned_meta = {"subject_id", "label", "site", "fold"}
    names = [column for column in table.columns if column not in banned_meta]
    if not names:
        raise ValueError("Aucune colonne de features.")
    return names


def _reject_banned(columns) -> None:
    for column in columns:
        lowered = str(column).lower()
        for part in BANNED_FEATURE_PARTS:
            if part in lowered:
                raise ValueError(
                    f"Colonne interdite « {column} » : ADOS, ADI-R et SRS ne sont pas des entrées."
                )


def _combat_fit_apply(X_train, sites_train, cov_train, cov_names, X_test, cov_test):
    """Ajuste ComBat sur le train. Applique l'effet moyen au site de test."""
    from neuroHarmonize import harmonizationLearn

    covars = _covar_frame(sites_train, cov_train, cov_names)
    model, harmonized = harmonizationLearn(
        np.asarray(X_train, dtype=float),
        covars,
        eb=True,
        smooth_terms=[],
    )
    transformed = _apply_average_site_effect(model, np.asarray(X_test, dtype=float), cov_test)
    if not np.isfinite(transformed).all():
        raise RuntimeError("ComBat a produit des valeurs non finies sur le site de test.")
    return np.asarray(harmonized, dtype=float), transformed, list(model["SITE_labels"])


def _apply_average_site_effect(model: dict, X: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Même formule que ComBat, avec gamma et delta moyens des sites d'entraînement."""
    n_samples, n_features = X.shape
    n_batch = int(model["info_dict"]["n_batch"])
    beta = np.asarray(model["B_hat"], dtype=float)
    pooled = np.asarray(model["var_pooled"], dtype=float).reshape(-1)
    grand = np.asarray(model["stand_mean"], dtype=float)[:, 0]
    n_covariates = beta.shape[0] - n_batch
    if covariates.size == 0:
        covariate_matrix = np.zeros((n_samples, n_covariates))
    else:
        covariate_matrix = np.asarray(covariates, dtype=float)
        if covariate_matrix.ndim == 1:
            covariate_matrix = covariate_matrix.reshape(-1, 1)
    if covariate_matrix.shape != (n_samples, n_covariates):
        raise RuntimeError(
            "Forme des covariables inattendue pour le site de test : "
            f"{covariate_matrix.shape}, attendu {(n_samples, n_covariates)}."
        )

    design = np.zeros((n_samples, n_batch + n_covariates))
    if n_covariates:
        design[:, n_batch:] = covariate_matrix
    model_mean = design @ beta
    grand_matrix = np.broadcast_to(grand, (n_samples, n_features))
    standardized = (X - grand_matrix - model_mean) / np.sqrt(pooled)

    gamma = np.asarray(model["gamma_star"], dtype=float).mean(axis=0)
    delta = np.maximum(np.asarray(model["delta_star"], dtype=float).mean(axis=0), 1e-8)
    corrected = (standardized - gamma) / np.sqrt(delta)
    return corrected * np.sqrt(pooled) + grand_matrix + model_mean


def _covar_frame(sites, covariates, names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({"SITE": [str(site) for site in sites]})
    if names:
        values = np.asarray(covariates, dtype=float)
        for index, name in enumerate(names):
            frame[name] = values[:, index]
    return frame


def _positive_scores(estimator, features: np.ndarray) -> np.ndarray:
    probabilities = estimator.predict_proba(features)
    positive = list(estimator.classes_).index(1)
    return probabilities[:, positive]


def _safe_auc(y_true, y_score) -> float:
    if pd.Series(y_true).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _bootstrap_auc(y_true: np.ndarray, y_score: np.ndarray, n_bootstrap: int, seed: int):
    if n_bootstrap <= 0:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    aucs = []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, n_samples, size=n_samples)
        if np.unique(y_true[chosen]).size < 2:
            continue
        aucs.append(roc_auc_score(y_true[chosen], y_score[chosen]))
    if not aucs:
        return float("nan"), float("nan"), 0
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high), len(aucs)
