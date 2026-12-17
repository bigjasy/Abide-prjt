"""Modèles revalidés par le rôle 5 : fichier de caractéristiques et grille de candidats.

Les grilles reprennent les familles retenues par chaque rôle, avec quelques
valeurs voisines. Le choix se fait dans la boucle interne de ``nested.py``.
Les candidats sont listés du plus régularisé au moins régularisé :
en cas d'égalité, le premier (le plus simple) l'emporte.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from evaluation.nested import Candidate

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MASTER = PROCESSED / "master_table.csv"
FOLDS = PROCESSED / "folds.csv"
RESULTS = ROOT / "results" / "role5"
PREDICTIONS = PROCESSED / "role5"


def logreg(C: float) -> Candidate:
    return Candidate(
        f"LogReg C={C:g}",
        LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=0),
    )


def svm_rbf(C: float) -> Candidate:
    return Candidate(
        f"SVM RBF C={C:g}",
        SVC(C=C, kernel="rbf", gamma="scale", probability=True, random_state=0),
    )


def extra_trees() -> Candidate:
    return Candidate(
        "ExtraTrees(600, leaf=5, max_features=0.3)",
        ExtraTreesClassifier(
            n_estimators=600, min_samples_leaf=5, max_features=0.3, n_jobs=1, random_state=0
        ),
    )


MODELS: dict[str, dict] = {
    "m0": {
        "label": "M0 phénotype",
        "features": PROCESSED / "features_phenotype.csv",
        "candidates": [logreg(0.01), logreg(0.1), logreg(1.0), svm_rbf(1.0)],
        "combat": False,
    },
    "smri": {
        "label": "sMRI",
        "features": PROCESSED / "features_smri.csv",
        "candidates": [logreg(0.0005), logreg(0.001), logreg(0.01), svm_rbf(1.0)],
        "combat": False,
    },
    "smri_combat": {
        "label": "sMRI + ComBat",
        "features": PROCESSED / "features_smri.csv",
        "candidates": [logreg(0.0005), logreg(0.001), logreg(0.01), svm_rbf(1.0)],
        "combat": True,
    },
    "m1": {
        "label": "M1 fMRI",
        "features": PROCESSED / "features_fmri.csv",
        "candidates": [logreg(0.001), logreg(0.005), logreg(0.01), logreg(0.05)],
        "combat": False,
    },
    "m2": {
        "label": "M2 phénotype + sMRI",
        "features": PROCESSED / "features_m2.csv",
        "candidates": [logreg(0.0005), logreg(0.001), logreg(0.01), svm_rbf(1.0), extra_trees()],
        "combat": False,
    },
    "m4": {
        "label": "M4 phénotype + sMRI + fMRI",
        "features": PROCESSED / "features_m4.csv",
        "candidates": [logreg(0.001), logreg(0.005), logreg(0.01), logreg(0.05)],
        "combat": False,
    },
    # Contrôle : le mouvement seul prédit-il le diagnostic ? (facteur de confusion fMRI)
    "motion": {
        "label": "Mouvement seul (contrôle)",
        "features": PROCESSED / "features_motion.csv",
        "candidates": [logreg(1.0)],
        "combat": False,
    },
}


def candidate_by_name(model: str, name: str) -> Candidate:
    for cand in MODELS[model]["candidates"]:
        if cand.name == name:
            return cand
    raise KeyError(f"{model} : candidat inconnu « {name} ».")
