"""Test court : pas de fuite du site test, puis baseline phénotype.

Lancer depuis la racine du dépôt :

    .\\.venv\\Scripts\\python.exe src/evaluation/test_evaluate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluate import (  # noqa: E402
    assert_no_test_leakage,
    leave_site_out,
    permuted_label_test,
)

MASTER = ROOT / "data" / "processed" / "master_table.csv"
FOLDS = ROOT / "data" / "processed" / "folds.csv"
FEATURES = ROOT / "data" / "processed" / "features_phenotype.csv"
PREDICTIONS = ROOT / "data" / "processed" / "phenotype_baseline_predictions.csv"
REPORT = ROOT / "reports" / "phenotype_baseline.txt"


def _write_phenotype_features() -> None:
    master = pd.read_csv(MASTER)
    features = master.loc[:, ["subject_id", "age", "sex", "fiq"]]
    features.to_csv(FEATURES, index=False)


def _synthetic_combat_does_not_fit_the_held_out_site(tmp: Path) -> None:
    """Trois sites fictifs. Le site C ne doit pas entrer dans ComBat."""
    rng = np.random.default_rng(1)
    rows = []
    for site, shift in (("A", 0.0), ("B", 1.5), ("C", -1.0)):
        for index in range(40):
            label = index % 2
            rows.append(
                {
                    "subject_id": f"{site}_{index}",
                    "site": site,
                    "fold": {"A": 0, "B": 1, "C": 2}[site],
                    "label": label,
                    "age": float(rng.normal(12 + shift, 1)),
                    "sex": label,
                    "fiq": float(rng.normal(100 + 5 * shift, 8)),
                }
            )
    frame = pd.DataFrame(rows)
    tmp.mkdir(parents=True, exist_ok=True)
    feature_csv = tmp / "features.csv"
    master_csv = tmp / "master.csv"
    folds_csv = tmp / "folds.csv"
    frame.loc[:, ["subject_id", "age", "sex", "fiq"]].to_csv(feature_csv, index=False)
    frame.loc[:, ["subject_id", "label"]].to_csv(master_csv, index=False)
    frame.loc[:, ["subject_id", "site", "fold"]].to_csv(folds_csv, index=False)
    result = leave_site_out(
        feature_csv,
        master_csv,
        folds_csv,
        combat=True,
        combat_covariates=["age", "sex"],
        n_bootstrap=20,
        seed=1,
    )
    assert_no_test_leakage(result)
    if not np.isfinite(result["predictions"]["y_score"]).all():
        raise AssertionError("Scores non finis avec ComBat sur un site tenu à l'écart.")


def _imputer_uses_only_the_training_rows(result: dict) -> None:
    """La médiane apprise égale celle du train, et bouge si on ajoute un sujet test."""
    features = pd.read_csv(FEATURES)
    audit = result["audits"][0]
    columns = ["age", "sex", "fiq"]
    train = features.loc[features["subject_id"].astype(str).isin(audit["train_ids"]), columns]
    learned = np.asarray(audit["imputer_statistics"], dtype=float)
    if not np.allclose(train.median().to_numpy(dtype=float), learned, equal_nan=True):
        raise AssertionError("La médiane imputée n'est pas celle du train seul.")
    everybody = features.loc[:, columns]
    full_median = everybody.median().to_numpy(dtype=float)
    if np.allclose(full_median, learned, equal_nan=True):
        raise AssertionError("L'imputation a été ajustée sur tous les sites, pas sur le train.")


def _real_data_leakage() -> dict:
    plain = leave_site_out(FEATURES, MASTER, FOLDS, combat=False, n_bootstrap=1000, seed=0)
    assert_no_test_leakage(plain)
    with_combat = leave_site_out(
        FEATURES,
        MASTER,
        FOLDS,
        combat=True,
        combat_covariates=["age", "sex"],
        n_bootstrap=200,
        seed=0,
    )
    assert_no_test_leakage(with_combat)
    return {"plain": plain, "combat": with_combat}


def _permutation_p_line(permutation: dict) -> str:
    """p = (1 + dépassements) / (1 + n). À zéro dépassement, ce n'est qu'une borne."""
    n_permutations = int(permutation["n_permutations"])
    n_ge = int(permutation["n_ge"])
    floor = 1 / (1 + n_permutations)
    if n_ge == 0:
        return (
            f"  p ≤ {floor:.3f} "
            f"(aucune des {n_permutations} permutations n'atteint l'AUC observée ; "
            f"plus petite valeur mesurable : 1/{1 + n_permutations})"
        )
    return f"  p = {permutation['p_value']:.3f} ({n_ge} permutations >= AUC observée)"


def _all_male_sites() -> list[str]:
    master = pd.read_csv(MASTER)
    sites = []
    for site, group in master.groupby("site", sort=True):
        if int((group["sex"] == 1).sum()) == 0:
            sites.append(str(site))
    return sites


def _write_report(plain: dict, combat: dict, permutation: dict) -> None:
    median_auc = float(plain["per_site"]["auc"].median())
    all_male = _all_male_sites()
    lines = [
        "Baseline phénotype (âge, sexe, QI) — régression logistique",
        "Validation leave-site-out. Imputation médiane et standardisation",
        "ajustées dans chaque pli d'entraînement seulement.",
        "ComBat n'est pas utilisé pour ce chiffre.",
        "",
        "Chiffres à citer",
        f"  Sujets : {plain['n_subjects']}",
        f"  AUC poolée : {plain['pooled_auc']:.3f}",
        f"  IC bootstrap 95 % ({plain['n_bootstrap']} tirages) : "
        f"[{plain['ci_low']:.3f}, {plain['ci_high']:.3f}]",
        f"  AUC médiane des sites : {median_auc:.3f}",
        "  Ne pas citer l'AUC d'un site seul : les petits effectifs bougent beaucoup.",
        "",
        f"{'site':<12} {'n':>5} {'TSA':>5} {'contrôle':>9} {'% femmes':>9} {'AUC':>7}",
    ]
    master = pd.read_csv(MASTER)
    female_pct = {
        str(site): 100.0 * float((group["sex"] == 1).mean())
        for site, group in master.groupby("site")
    }
    for row in plain["per_site"].itertuples(index=False):
        lines.append(
            f"{row.site:<12} {row.n:5d} {row.n_asd:5d} {row.n_control:9d} "
            f"{female_pct[str(row.site)]:8.1f}% {row.auc:7.3f}"
        )
    lines.extend(
        [
            "",
            "Analyse par sexe, plus tard",
            "  Sites sans aucune femme : " + ", ".join(all_male) + ".",
            "  On ne peut pas y estimer une performance chez les femmes.",
            "  Les résultats par sexe se font sur l'ensemble poolé, ou seulement",
            "  sur les sites qui incluent des femmes.",
            "",
            f"Test à étiquettes permutées ({permutation['n_permutations']} permutations)",
            f"  AUC observée : {permutation['pooled_auc']:.3f}",
            f"  AUC moyenne sous permutation : {permutation['null_mean']:.3f}",
            _permutation_p_line(permutation),
            "",
            "ComBat (contrôle technique, pas le chiffre à citer)",
            "  Pour un site absent de l'entraînement, on applique l'effet de site",
            "  moyen des sites d'entraînement. Aucun paramètre n'est estimé",
            "  sur le site de test. Covariables protégées : âge et sexe.",
            f"  AUC poolée : {combat['pooled_auc']:.3f}",
            f"  IC bootstrap 95 % : [{combat['ci_low']:.3f}, {combat['ci_high']:.3f}]",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    _write_phenotype_features()
    _synthetic_combat_does_not_fit_the_held_out_site(ROOT / "data" / "interim" / "leakage_check")
    print("Test synthétique ComBat : OK (le site tenu à l'écart n'est pas ajusté).")
    results = _real_data_leakage()
    _imputer_uses_only_the_training_rows(results["plain"])
    print("Test fuite ABIDE : OK (imputation, standardisation, ComBat, classifieur).")
    print("Permutation des étiquettes (1000)...")
    permutation = permuted_label_test(
        FEATURES,
        MASTER,
        FOLDS,
        n_permutations=1000,
        combat=False,
        seed=0,
        progress=True,
    )
    plain = results["plain"]
    plain["predictions"].to_csv(PREDICTIONS, index=False)
    _write_report(plain, results["combat"], permutation)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
