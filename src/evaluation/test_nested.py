"""Tests courts de la validation imbriquée (rôle 5).

    python src/evaluation/test_nested.py
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluate import leave_site_out  # noqa: E402
from evaluation.nested import (  # noqa: E402
    Candidate,
    assert_nested_no_leakage,
    nested_leave_site_out,
)

warnings.filterwarnings("ignore", category=FutureWarning)
MASTER = ROOT / "data" / "processed" / "master_table.csv"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
PHENOTYPE = ROOT / "data" / "processed" / "features_phenotype.csv"


def _synthetic(tmp: Path):
    """Quatre sites fictifs avec un fort effet de site sur une variable."""
    rng = np.random.default_rng(3)
    rows, master, folds = [], [], []
    for fold, site in enumerate(["A", "B", "C", "D"]):
        for k in range(30):
            sid = f"{site}_{k:03d}"
            label = k % 2
            rows.append(
                {
                    "subject_id": sid,
                    "age": rng.normal(20, 5),
                    "sex": float(k % 3 == 0),
                    "x1": label + rng.normal(0, 1) + 3 * fold,
                    "x2": rng.normal(0, 1),
                }
            )
            master.append({"subject_id": sid, "label": label})
            folds.append({"subject_id": sid, "site": site, "fold": fold})
    paths = [tmp / "features.csv", tmp / "master.csv", tmp / "folds.csv"]
    for frame, path in zip((rows, master, folds), paths):
        pd.DataFrame(frame).to_csv(path, index=False)
    return paths


def test_synthetic_no_leakage(tmp: Path) -> None:
    features, master, folds = _synthetic(tmp)
    cands = [
        Candidate("C=0.01", LogisticRegression(C=0.01, max_iter=2000)),
        Candidate("C=1", LogisticRegression(C=1.0, max_iter=2000)),
    ]
    for combat in (False, True):
        result = nested_leave_site_out(
            features, master, folds, cands, combat=combat,
            combat_covariates=["age", "sex"] if combat else None,
            n_bootstrap=50, progress=False,
        )
        assert_nested_no_leakage(result)
        for audit in result["audits"]:
            assert audit["test_site"] not in audit["inner_sites"]
            assert len(audit["inner_sites"]) == 3
        assert result["n_subjects"] == 120
        assert set(result["per_site"]["chosen"]) <= {"C=0.01", "C=1"}
    print("ok  synthétique : aucun site de test dans la boucle interne (avec et sans ComBat)")


def test_single_candidate_equals_shared_evaluator() -> None:
    """Un seul candidat : pas de choix, on doit retrouver evaluate.py à l'identique."""
    estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    shared = leave_site_out(PHENOTYPE, MASTER, FOLDS, estimator=estimator, n_bootstrap=0)
    nested = nested_leave_site_out(
        PHENOTYPE, MASTER, FOLDS, [Candidate("LR", estimator)], n_bootstrap=0, progress=False
    )
    a = shared["predictions"].set_index("subject_id")["y_score"]
    b = nested["predictions"].set_index("subject_id")["y_score"].loc[a.index]
    assert np.allclose(a.to_numpy(), b.to_numpy()), "Les prédictions diffèrent."
    assert abs(shared["pooled_auc"] - nested["pooled_auc"]) < 1e-12
    print(f"ok  un candidat = evaluate.py (AUC {nested['pooled_auc']:.3f})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_synthetic_no_leakage(Path(tmp))
    test_single_candidate_equals_shared_evaluator()
    print("Tous les tests passent.")
