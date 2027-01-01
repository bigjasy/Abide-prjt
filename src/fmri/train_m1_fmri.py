"""Entraîne et évalue les modèles M1-fMRI (Rôle 3) via src/evaluation/evaluate.py.

Respecte strictement les règles du projet :
- Validation leave-site-out sur folds.csv uniquement.
- Toute réduction de dimension (PCA, SelectKBest) est placée dans un Pipeline
  scikit-learn ajusté uniquement sur les 17 sites d'entraînement de chaque pli.
- Vérification anti-fuite systématique via assert_no_test_leakage().
- Sauvegarde les prédictions du meilleur modèle dans
  data/processed/fmri_m1_predictions.csv et le rapport dans reports/fmri_m1.txt.

Usage :
    .\\.venv\\Scripts\\python.exe src/fmri/train_m1_fmri.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluate import (  # noqa: E402
    assert_no_test_leakage,
    leave_site_out,
    permuted_label_test,
)

MASTER_CSV = ROOT / "data" / "processed" / "master_table.csv"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
FEATURES_CSV = ROOT / "data" / "processed" / "features_fmri.csv"
PRED_CSV = ROOT / "data" / "processed" / "fmri_m1_predictions.csv"
REPORT_TXT = ROOT / "reports" / "fmri_m1.txt"


def build_candidates() -> list[tuple[str, object]]:
    """Construit les pipelines M1-fMRI candidats (famille M1 du cahier des charges)."""
    return [
        (
            "LogReg L2 (C=0.01, sans PCA)",
            LogisticRegression(C=0.01, solver="lbfgs", max_iter=2000, random_state=0),
        ),
        (
            "LogReg L2 (C=0.005, sans PCA)",
            LogisticRegression(C=0.005, solver="lbfgs", max_iter=2000, random_state=0),
        ),
        (
            "PCA(100) + LogReg L2 (C=0.1)",
            Pipeline(
                [
                    ("pca", PCA(n_components=100, random_state=0)),
                    ("clf", LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000, random_state=0)),
                ]
            ),
        ),
        (
            "PCA(200) + LogReg L2 (C=0.05)",
            Pipeline(
                [
                    ("pca", PCA(n_components=200, random_state=0)),
                    ("clf", LogisticRegression(C=0.05, solver="lbfgs", max_iter=2000, random_state=0)),
                ]
            ),
        ),
        (
            "SelectKBest(1000) + LogReg L2 (C=0.01)",
            Pipeline(
                [
                    ("select", SelectKBest(score_func=f_classif, k=1000)),
                    ("clf", LogisticRegression(C=0.01, solver="lbfgs", max_iter=2000, random_state=0)),
                ]
            ),
        ),
        (
            "LinearSVC calibré (C=0.005)",
            CalibratedClassifierCV(
                LinearSVC(C=0.005, max_iter=5000, random_state=0),
                cv=5,
            ),
        ),
        (
            "PCA(100) + RandomForest(300)",
            Pipeline(
                [
                    ("pca", PCA(n_components=100, random_state=0)),
                    ("clf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)),
                ]
            ),
        ),
        (
            "PCA(100) + HistGradientBoosting",
            Pipeline(
                [
                    ("pca", PCA(n_components=100, random_state=0)),
                    ("clf", HistGradientBoostingClassifier(random_state=0)),
                ]
            ),
        ),
    ]


def _permutation_line(perm: dict) -> str:
    n_perm = int(perm["n_permutations"])
    n_ge = int(perm["n_ge"])
    floor = 1 / (1 + n_perm)
    if n_ge == 0:
        return (
            f"  p <= {floor:.4f} "
            f"(aucune des {n_perm} permutations n'atteint l'AUC observée)"
        )
    return f"  p = {perm['p_value']:.4f} ({n_ge}/{n_perm} permutations >= AUC observée)"


def write_report(
    comparison_rows: list[dict],
    best_name: str,
    best_combat: bool,
    best_res: dict,
    perm_res: dict | None,
) -> None:
    per_site = best_res["per_site"].sort_values("site")
    median_auc = float(per_site["auc"].median())
    lines = [
        "Modèle M1-fMRI (CC200 Fisher-z) — Validation leave-site-out (18 sites)",
        "Imputation, standardisation, ComBat et réduction de dimension (si utilisée)",
        "ajustés strictement dans chaque pli d'entraînement.",
        "",
        "Comparaison des modèles candidats",
        f"{'Modèle':<42} {'ComBat':<7} {'AUC':>7} {'IC 95 %':>18}",
    ]
    for row in comparison_rows:
        ci = f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
        lines.append(
            f"{row['name']:<42} {str(row['combat']):<7} {row['pooled_auc']:>7.3f} {ci:>18}"
        )

    lines.extend(
        [
            "",
            f"Meilleur modèle retenu : {best_name} (ComBat={best_combat})",
            f"  Sujets : {best_res['n_subjects']}",
            f"  AUC poolée : {best_res['pooled_auc']:.3f}",
            f"  IC bootstrap 95 % ({best_res['n_bootstrap']} tirages) : "
            f"[{best_res['ci_low']:.3f}, {best_res['ci_high']:.3f}]",
            f"  AUC médiane des sites : {median_auc:.3f}",
            f"  Baseline phénotype à battre : 0.594",
            "",
            f"{'site':<12} {'n':>5} {'TSA':>5} {'contrôle':>9} {'AUC':>7}",
        ]
    )
    for row in per_site.itertuples(index=False):
        lines.append(
            f"{row.site:<12} {row.n:5d} {row.n_asd:5d} {row.n_control:9d} {row.auc:7.3f}"
        )

    if perm_res is not None:
        lines.extend(
            [
                "",
                f"Test à étiquettes permutées ({perm_res['n_permutations']} permutations)",
                f"  AUC observée : {perm_res['pooled_auc']:.3f}",
                f"  AUC moyenne sous permutation : {perm_res['null_mean']:.3f}",
                _permutation_line(perm_res),
            ]
        )

    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement et évaluation M1-fMRI")
    parser.add_argument(
        "--permutations",
        type=int,
        default=100,
        help="Nombre de permutations pour le test de contrôle négatif (0 pour ignorer).",
    )
    parser.add_argument(
        "--skip-combat",
        action="store_true",
        help="Ne pas tester ComBat (plus rapide pour un premier test).",
    )
    args = parser.parse_args()

    if not FEATURES_CSV.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {FEATURES_CSV}. Lancez d'abord src/fmri/build_features.py."
        )

    candidates = build_candidates()
    comparison_rows: list[dict] = []
    best_score = -1.0
    best_cfg: tuple[str, object, bool] | None = None

    print("Évaluation des modèles M1-fMRI (sans ComBat)...", flush=True)
    for name, est in candidates:
        res = leave_site_out(
            FEATURES_CSV,
            MASTER_CSV,
            FOLDS_CSV,
            combat=False,
            estimator=est,
            n_bootstrap=200,
            seed=0,
            collect_audit=True,
        )
        assert_no_test_leakage(res)
        print(
            f"  {name:<42} AUC={res['pooled_auc']:.3f} "
            f"[{res['ci_low']:.3f}, {res['ci_high']:.3f}]",
            flush=True,
        )
        comparison_rows.append(
            {
                "name": name,
                "combat": False,
                "pooled_auc": res["pooled_auc"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
            }
        )
        if res["pooled_auc"] > best_score:
            best_score = res["pooled_auc"]
            best_cfg = (name, est, False)

    if not args.skip_combat and best_cfg is not None:
        print("\nTest avec ComBat sur les 2 meilleurs modèles sans ComBat...", flush=True)
        top2 = sorted(comparison_rows, key=lambda r: r["pooled_auc"], reverse=True)[:2]
        est_map = dict(candidates)
        for row in top2:
            name = row["name"]
            est = est_map[name]
            res_c = leave_site_out(
                FEATURES_CSV,
                MASTER_CSV,
                FOLDS_CSV,
                combat=True,
                estimator=est,
                n_bootstrap=200,
                seed=0,
                collect_audit=True,
            )
            assert_no_test_leakage(res_c)
            print(
                f"  {name:<42} (ComBat) AUC={res_c['pooled_auc']:.3f} "
                f"[{res_c['ci_low']:.3f}, {res_c['ci_high']:.3f}]",
                flush=True,
            )
            comparison_rows.append(
                {
                    "name": name,
                    "combat": True,
                    "pooled_auc": res_c["pooled_auc"],
                    "ci_low": res_c["ci_low"],
                    "ci_high": res_c["ci_high"],
                }
            )
            if res_c["pooled_auc"] > best_score:
                best_score = res_c["pooled_auc"]
                best_cfg = (name, est, True)

    assert best_cfg is not None
    best_name, best_est, best_combat = best_cfg
    print(f"\nÉvaluation finale (1000 bootstrap) : {best_name} (ComBat={best_combat})", flush=True)
    final_res = leave_site_out(
        FEATURES_CSV,
        MASTER_CSV,
        FOLDS_CSV,
        combat=best_combat,
        estimator=best_est,
        n_bootstrap=1000,
        seed=0,
        collect_audit=True,
    )
    assert_no_test_leakage(final_res)

    PRED_CSV.parent.mkdir(parents=True, exist_ok=True)
    final_res["predictions"].to_csv(PRED_CSV, index=False)
    print(f"Prédictions sauvegardées : {PRED_CSV}", flush=True)

    perm_res = None
    if args.permutations > 0:
        print(f"Test de permutation ({args.permutations} tirages)...", flush=True)
        perm_res = permuted_label_test(
            FEATURES_CSV,
            MASTER_CSV,
            FOLDS_CSV,
            n_permutations=args.permutations,
            combat=best_combat,
            estimator=best_est,
            seed=0,
            progress=True,
        )

    write_report(comparison_rows, best_name, best_combat, final_res, perm_res)
    print(f"Rapport sauvegardé : {REPORT_TXT}", flush=True)
    print(
        f"\nRÉSULTAT FINAL M1-fMRI : AUC = {final_res['pooled_auc']:.3f} "
        f"[{final_res['ci_low']:.3f}, {final_res['ci_high']:.3f}] "
        f"(vs baseline 0.594)",
        flush=True,
    )


if __name__ == "__main__":
    main()
