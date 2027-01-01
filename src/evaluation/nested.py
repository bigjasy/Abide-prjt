"""Validation leave-site-out imbriquée (rôle 5).

Les rôles 2 à 4 ont choisi leur meilleur modèle sur les scores leave-site-out
qu'ils rapportent : ce score est optimiste. Ici, le choix se fait sans
jamais regarder le site de test.

Boucle externe : les 18 plis de ``folds.csv`` (un site = un pli).
Boucle interne : leave-site-out sur les 17 sites d'entraînement seulement.
  Pour chaque candidat, on calcule l'AUC poolée des prédictions internes,
  puis on garde le meilleur. Le seuil de décision (Youden) est aussi choisi
  sur ces prédictions internes.
Le candidat retenu est réajusté sur les 17 sites, puis appliqué au 18e.

Dans chaque pli (interne et externe) on reprend exactement les étapes de
``evaluate.py`` : imputation médiane, standardisation, puis ComBat si demandé
(effet de site moyen pour le site jamais vu, via ``_combat_fit_apply``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from evaluation import evaluate as ev


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: object


@lru_cache(maxsize=2)
def load_table(features_csv: str, master_csv: str, folds_csv: str) -> pd.DataFrame:
    """``evaluate._load`` mis en cache : le CSV fMRI fait 150 Mo."""
    return ev._load(features_csv, master_csv, folds_csv)


def preprocess(X_train, X_test, sites_train, cov_index, combat: bool):
    """Mêmes étapes que ``leave_site_out``, ajustées sur le train seulement."""
    imputer = SimpleImputer(strategy="median")
    X_train_i = imputer.fit_transform(X_train)
    X_test_i = imputer.transform(X_test)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_i)
    X_test_s = scaler.transform(X_test_i)
    combat_sites: list[str] = []
    if combat:
        X_train_s, X_test_s, combat_sites = ev._combat_fit_apply(
            X_train_s,
            list(sites_train),
            X_train_i[:, cov_index],
            [str(i) for i in cov_index],
            X_test_s,
            X_test_i[:, cov_index],
        )
    return X_train_s, X_test_s, [str(s) for s in combat_sites], int(scaler.n_samples_seen_)


def scores_of(estimator, X) -> np.ndarray:
    return ev._positive_scores(estimator, X)


def youden_threshold(y_true, y_score) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    best = int(np.argmax(tpr - fpr))
    return float(np.clip(thresholds[best], 0.0, 1.0))


def nested_leave_site_out(
    features_csv: str | Path,
    master_csv: str | Path,
    folds_csv: str | Path,
    candidates: list[Candidate],
    *,
    combat: bool = False,
    combat_covariates: list[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
    n_jobs: int = 1,
    outer_hook: Callable | None = None,
    progress: bool = True,
) -> dict:
    """Retourne prédictions externes, AUC, IC bootstrap, choix par pli et audits.

    ``outer_hook(model, X_test, y_test, feature_names, seed)`` est appelé sur le
    modèle externe de chaque pli (interprétation) ; son résultat est renvoyé.
    """
    if not candidates:
        raise ValueError("Aucun candidat.")
    table = load_table(str(features_csv), str(master_csv), str(folds_csv))
    names = ev._feature_names(table)
    covariates = list(combat_covariates or [])
    unknown = [c for c in covariates if c not in names]
    if unknown:
        raise ValueError(f"Covariables ComBat inconnues : {unknown}")
    cov_index = [names.index(c) for c in covariates]

    X = table.loc[:, names].to_numpy(dtype=float)
    y = table["label"].to_numpy(dtype=int)
    sites = table["site"].astype(str).to_numpy()
    ids = table["subject_id"].astype(str).to_numpy()
    folds = (
        table.loc[:, ["fold", "site"]].drop_duplicates().sort_values("fold").itertuples(index=False)
    )
    jobs = [(int(fold), str(site)) for fold, site in folds]

    shared = (X, y, sites, ids, names, candidates, cov_index, combat, outer_hook, seed)
    if n_jobs == 1:
        outputs = []
        for fold, site in jobs:
            outputs.append(_outer_fold(fold, site, *shared))
            if progress:
                print(f"  pli {fold:2d} {site:9s} -> {outputs[-1]['chosen']}", flush=True)
    else:
        from joblib import Parallel, delayed

        outputs = Parallel(n_jobs=n_jobs, verbose=5 if progress else 0)(
            delayed(_outer_fold)(fold, site, *shared) for fold, site in jobs
        )

    predictions = pd.concat([o["predictions"] for o in outputs], ignore_index=True)
    if predictions["subject_id"].duplicated().any():
        raise RuntimeError("Un sujet a été prédit deux fois.")
    pooled = float(roc_auc_score(predictions["y_true"], predictions["y_score"]))
    low, high, n_used = ev._bootstrap_auc(
        predictions["y_true"].to_numpy(), predictions["y_score"].to_numpy(), n_bootstrap, seed
    )
    per_site = pd.DataFrame(
        [
            {
                "site": o["site"],
                "fold": o["fold"],
                "n": len(o["predictions"]),
                "n_asd": int(o["predictions"]["y_true"].sum()),
                "n_control": int((o["predictions"]["y_true"] == 0).sum()),
                "auc": ev._safe_auc(o["predictions"]["y_true"], o["predictions"]["y_score"]),
                "chosen": o["chosen"],
                "threshold": o["threshold"],
            }
            for o in outputs
        ]
    )
    selection = pd.DataFrame(
        [{"fold": o["fold"], "site": o["site"], **o["inner_auc"]} for o in outputs]
    )
    return {
        "pooled_auc": pooled,
        "ci_low": low,
        "ci_high": high,
        "n_bootstrap": n_used,
        "predictions": predictions,
        "per_site": per_site,
        "selection": selection,
        "audits": [o["audit"] for o in outputs],
        "hook": [o["hook"] for o in outputs],
        "combat": combat,
        "feature_names": names,
        "n_subjects": int(len(predictions)),
    }


def _outer_fold(fold, site, X, y, sites, ids, names, candidates, cov_index, combat, hook, seed):
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    test = sites == site
    train = ~test
    train_sites = sorted(set(sites[train]))
    if site in train_sites:
        raise RuntimeError(f"Fuite : le site {site} est dans la boucle interne.")

    # Boucle interne : uniquement les sites d'entraînement.
    inner_scores = {c.name: np.full(train.sum(), np.nan) for c in candidates}
    X_tr, y_tr, s_tr = X[train], y[train], sites[train]
    for inner_site in train_sites:
        val = s_tr == inner_site
        fit = ~val
        if np.unique(y_tr[fit]).size < 2:
            raise RuntimeError(f"Train interne sans les deux classes ({site}/{inner_site}).")
        A, B, _, _ = preprocess(X_tr[fit], X_tr[val], s_tr[fit], cov_index, combat)
        for cand in candidates:
            model = clone(cand.estimator).fit(A, y_tr[fit])
            inner_scores[cand.name][val] = scores_of(model, B)
    inner_auc = {name: float(roc_auc_score(y_tr, s)) for name, s in inner_scores.items()}
    chosen = max(candidates, key=lambda c: inner_auc[c.name]).name  # égalité : le premier
    threshold = youden_threshold(y_tr, inner_scores[chosen])

    # Modèle externe : réajusté sur les 17 sites, appliqué au site tenu à l'écart.
    estimator = next(c.estimator for c in candidates if c.name == chosen)
    A, B, combat_sites, n_scaler = preprocess(X_tr, X[test], s_tr, cov_index, combat)
    if site in combat_sites:
        raise RuntimeError(f"ComBat a vu le site de test {site}.")
    model = clone(estimator).fit(A, y_tr)
    score = scores_of(model, B)

    train_ids = ids[train].tolist()
    test_ids = ids[test].tolist()
    predictions = pd.DataFrame(
        {
            "subject_id": test_ids,
            "site": site,
            "fold": fold,
            "y_true": y[test],
            "y_score": score,
            "threshold": threshold,
            "y_pred": (score >= threshold).astype(int),
            "chosen": chosen,
        }
    )
    audit = {
        "fold": fold,
        "test_site": site,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "inner_sites": train_sites,
        "n_samples_scaler": n_scaler,
        "combat_sites": combat_sites,
        "fit_ids": {
            "imputer": train_ids,
            "scaler": train_ids,
            "combat": train_ids if combat else [],
            "classifier": train_ids,
            "selection": train_ids,
        },
    }
    hook_out = hook(model, B, y[test], names, seed) if hook is not None else None
    return {
        "fold": fold,
        "site": site,
        "predictions": predictions,
        "chosen": chosen,
        "threshold": threshold,
        "inner_auc": inner_auc,
        "audit": audit,
        "hook": hook_out,
    }


def assert_nested_no_leakage(result: dict) -> None:
    """Audit de ``evaluate.py`` + le site de test absent de la boucle interne."""
    ev.assert_no_test_leakage(result)
    for audit in result["audits"]:
        if audit["test_site"] in set(audit["inner_sites"]):
            raise AssertionError(f"Le site {audit['test_site']} a servi à choisir le modèle.")
