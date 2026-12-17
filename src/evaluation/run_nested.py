"""Lance la validation imbriquée d'un modèle et enregistre les résultats (rôle 5).

Usage :
    python src/evaluation/run_nested.py --model m1 --n-jobs 4
    python src/evaluation/run_nested.py --model all

Sorties :
    data/processed/role5/nested_<modèle>_predictions.csv  (une ligne par sujet)
    results/role5/nested_<modèle>_per_site.csv
    results/role5/nested_<modèle>_selection.csv           (AUC interne par candidat)
    results/role5/nested_<modèle>_summary.json
    results/role5/nested_<modèle>_interpretation.npz      (coefficients, importances)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.nested import assert_nested_no_leakage, nested_leave_site_out  # noqa: E402
from evaluation.role5_models import FOLDS, MASTER, MODELS, PREDICTIONS, RESULTS  # noqa: E402
from interpretation.hooks import interpretation_hook  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def run(model: str, n_jobs: int, n_bootstrap: int) -> dict:
    spec = MODELS[model]
    print(f"== {model} : {spec['label']} ({len(spec['candidates'])} candidats)", flush=True)
    start = time.time()
    result = nested_leave_site_out(
        spec["features"],
        MASTER,
        FOLDS,
        spec["candidates"],
        combat=spec["combat"],
        combat_covariates=spec.get("combat_covariates"),
        n_bootstrap=n_bootstrap,
        n_jobs=n_jobs,
        outer_hook=interpretation_hook,
    )
    assert_nested_no_leakage(result)
    elapsed = time.time() - start

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(PREDICTIONS / f"nested_{model}_predictions.csv", index=False)
    result["per_site"].to_csv(RESULTS / f"nested_{model}_per_site.csv", index=False)
    result["selection"].to_csv(RESULTS / f"nested_{model}_selection.csv", index=False)
    _save_interpretation(model, result)

    pred = result["predictions"]
    tp = int(((pred.y_pred == 1) & (pred.y_true == 1)).sum())
    tn = int(((pred.y_pred == 0) & (pred.y_true == 0)).sum())
    sens = tp / int((pred.y_true == 1).sum())
    spec_ = tn / int((pred.y_true == 0).sum())
    summary = {
        "model": model,
        "label": spec["label"],
        "n_subjects": result["n_subjects"],
        "n_features": len(result["feature_names"]),
        "combat": spec["combat"],
        "candidates": [c.name for c in spec["candidates"]],
        "pooled_auc": result["pooled_auc"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "median_site_auc": float(result["per_site"]["auc"].median()),
        "sensitivity_inner_threshold": sens,
        "specificity_inner_threshold": spec_,
        "balanced_accuracy_inner_threshold": (sens + spec_) / 2,
        "chosen_counts": result["per_site"]["chosen"].value_counts().to_dict(),
        "audit": "OK",
        "seconds": round(elapsed, 1),
    }
    with (RESULTS / f"nested_{model}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(
        f"   AUC imbriquée {summary['pooled_auc']:.3f} "
        f"[{summary['ci_low']:.3f}, {summary['ci_high']:.3f}] "
        f"choix {summary['chosen_counts']} ({elapsed:.0f} s)",
        flush=True,
    )
    return summary


def _save_interpretation(model: str, result: dict) -> None:
    hooks = result["hook"]
    arrays = {"feature_names": np.asarray(result["feature_names"])}
    arrays["sites"] = np.asarray([a["test_site"] for a in result["audits"]])
    arrays["n_test"] = np.asarray([len(a["test_ids"]) for a in result["audits"]])
    for key in ("coef", "auc_drop"):
        values = [h[key] for h in hooks]
        # Les plis où le modèle n'est pas linéaire n'ont pas de coefficient : NaN.
        if any(v is not None for v in values):
            width = len(result["feature_names"])
            arrays[key] = np.vstack(
                [v if v is not None else np.full(width, np.nan) for v in values]
            ).astype(np.float32)
    np.savez_compressed(RESULTS / f"nested_{model}_interpretation.npz", **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()
    models = list(MODELS) if args.model == "all" else [args.model]
    for model in models:
        run(model, args.n_jobs, args.n_bootstrap)


if __name__ == "__main__":
    main()
