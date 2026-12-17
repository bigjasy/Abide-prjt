"""Fusionne les blocs de permutations et calcule p (rôle 5).

p = (nombre de permutations avec AUC >= AUC observée + 1) / (N + 1),
la même formule que ``permuted_label_test`` ; avec 1000 permutations,
la plus petite valeur possible est 1/1001 (on écrit alors p ≤ 1/1001).

Usage :
    python src/evaluation/merge_permutations.py --model m1
    python src/evaluation/merge_permutations.py --model m1 --dir /content/drive/MyDrive/abide_perm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.permutation_blocks import DEFAULT_OUT, N_BLOCKS, PER_BLOCK  # noqa: E402
from evaluation.role5_models import MODELS, RESULTS  # noqa: E402

FIGURES = ROOT / "rapport" / "figures"


def merge(model: str, directory: Path, n_blocks: int = N_BLOCKS,
          expected: int | None = None, allow_partial: bool = False) -> dict:
    expected = expected if expected is not None else n_blocks * PER_BLOCK
    paths = [directory / f"{model}_block{b}.npz" for b in range(n_blocks)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing and not allow_partial:
        raise FileNotFoundError(f"Blocs manquants : {missing}")
    blocks = [np.load(p) for p in paths if p.is_file()]
    if not blocks:
        raise FileNotFoundError(f"Aucun bloc pour {model} dans {directory}")

    configs = {str(b["config"]) for b in blocks}
    observed = {float(b["observed_auc"]) for b in blocks}
    seeds = [int(b["seed"]) for b in blocks]
    if len(configs) != 1 or len(observed) != 1:
        raise ValueError(f"Blocs incohérents : configurations {configs}, AUC observées {observed}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Deux blocs ont la même graine : {seeds}")

    nulls = np.concatenate([b["null_aucs"] for b in blocks])
    if not allow_partial and nulls.size != expected:
        raise ValueError(f"{nulls.size} permutations au lieu de {expected}.")
    auc = observed.pop()
    n_ge = int(np.sum(nulls >= auc))
    p_value = (n_ge + 1) / (nulls.size + 1)
    return {
        "model": model,
        "label": MODELS[model]["label"],
        "config": configs.pop(),
        "observed_auc": auc,
        "n_permutations": int(nulls.size),
        "n_ge": n_ge,
        "p_value": p_value,
        "p_is_bound": n_ge == 0,
        "null_mean": float(nulls.mean()),
        "null_sd": float(nulls.std(ddof=1)),
        "null_q95": float(np.quantile(nulls, 0.95)),
        "seeds": seeds,
        "missing_blocks": missing,
        "null_aucs": nulls,
    }


def plot(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.hist(summary["null_aucs"], bins=40, color="#9aa5b1", edgecolor="white")
    ax.axvline(summary["observed_auc"], color="#c0392b", lw=2, label="AUC observée")
    ax.axvline(0.5, color="black", lw=0.8, ls=":")
    sign = "≤" if summary["p_is_bound"] else "="
    ax.set_title(f"{summary['label']} — p {sign} {summary['p_value']:.4f} "
                 f"({summary['n_permutations']} permutations)", fontsize=9)
    ax.set_xlabel("AUC poolée sous étiquettes permutées")
    ax.set_ylabel("Nombre")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-blocks", type=int, default=N_BLOCKS)
    parser.add_argument("--expected", type=int, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    summary = merge(args.model, args.dir, args.n_blocks, args.expected, args.allow_partial)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in summary.items() if k != "null_aucs"}
    (RESULTS / f"permutation_{args.model}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.save(RESULTS / f"permutation_{args.model}_null.npy", summary["null_aucs"])
    plot(summary, FIGURES / f"permutation_{args.model}.png")
    sign = "≤" if summary["p_is_bound"] else "="
    print(f"{args.model} : AUC {summary['observed_auc']:.3f}, moyenne nulle "
          f"{summary['null_mean']:.3f}, p {sign} {summary['p_value']:.4f} "
          f"({summary['n_permutations']} permutations)")


if __name__ == "__main__":
    main()
