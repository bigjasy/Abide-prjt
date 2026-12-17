"""Test à étiquettes permutées, découpé en blocs (rôle 5).

1000 permutations = 5 blocs de 200, chacun avec sa propre graine.
Chaque bloc est écrit dans ``--out-dir`` dès qu'il est fini (par exemple un
dossier Google Drive). Un bloc déjà présent est sauté : si la session coupe,
on ne perd que le bloc en cours. ``merge_permutations.py`` fusionne ensuite.

Chaque permutation rejoue ``evaluate.leave_site_out`` (code partagé) avec
``label_by_subject`` : les sites ne bougent pas, seul le diagnostic est mélangé,
comme ``permuted_label_test`` du rôle 1.

La configuration testée est fixe : par défaut, le candidat le plus souvent
choisi par la validation imbriquée (``results/role5/nested_<modèle>_per_site.csv``).

Usage :
    python src/evaluation/permutation_blocks.py --model m1 --block 0
    python src/evaluation/permutation_blocks.py --model m1 --block all --out-dir /content/drive/MyDrive/abide_perm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import evaluate as ev  # noqa: E402
from evaluation.role5_models import FOLDS, MASTER, MODELS, RESULTS, candidate_by_name  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

N_BLOCKS = 5
PER_BLOCK = 200
BASE_SEED = 20261217
DEFAULT_OUT = RESULTS / "permutations"

# Le CSV fMRI fait 150 Mo : on le lit une fois, pas 1000 fois.
# leave_site_out ne modifie pas la table qu'il reçoit.
ev._load = lru_cache(maxsize=2)(ev._load)


def block_seed(block: int) -> int:
    return BASE_SEED + 1000 * block


def chosen_config(model: str) -> str:
    """Candidat le plus souvent retenu par la validation imbriquée."""
    per_site = RESULTS / f"nested_{model}_per_site.csv"
    if per_site.is_file():
        counts = pd.read_csv(per_site)["chosen"].value_counts()
        return str(counts.index[0])
    return MODELS[model]["candidates"][0].name


def _evaluate(model: str, config: str, label_by_subject=None) -> dict:
    spec = MODELS[model]
    result = ev.leave_site_out(
        str(spec["features"]),
        str(MASTER),
        str(FOLDS),
        combat=spec["combat"],
        combat_covariates=spec.get("combat_covariates"),
        estimator=candidate_by_name(model, config).estimator,
        n_bootstrap=0,
        label_by_subject=label_by_subject,
        collect_audit=False,
    )
    return result


def observed(model: str, config: str, out_dir: Path) -> dict:
    path = out_dir / f"{model}_observed.json"
    if path.is_file():
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["config"] == config:
            return info
    result = _evaluate(model, config)
    pred = result["predictions"]
    info = {
        "model": model,
        "config": config,
        "pooled_auc": result["pooled_auc"],
        "subject_ids": pred["subject_id"].tolist(),
        "y_true": pred["y_true"].astype(int).tolist(),
    }
    _atomic_write_text(path, json.dumps(info))
    return info


def run_block(model: str, block: int, out_dir: Path, n_perm: int, config: str) -> Path:
    path = out_dir / f"{model}_block{block}.npz"
    if path.is_file():
        print(f"bloc {block} déjà présent : {path}", flush=True)
        return path
    obs = observed(model, config, out_dir)
    seed = block_seed(block)
    rng = np.random.default_rng(seed)
    ids, y_true = obs["subject_ids"], np.asarray(obs["y_true"])
    nulls = np.empty(n_perm)
    start = time.time()
    for k in range(n_perm):
        shuffled = rng.permutation(y_true)
        nulls[k] = _evaluate(model, config, dict(zip(ids, shuffled)))["pooled_auc"]
        if (k + 1) % 10 == 0:
            rate = (time.time() - start) / (k + 1)
            print(f"  bloc {block} : {k + 1}/{n_perm} ({rate:.1f} s/perm)", flush=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp, null_aucs=nulls, seed=seed, block=block, config=config,
        observed_auc=obs["pooled_auc"], model=model,
    )
    os.replace(tmp, path)
    print(f"bloc {block} enregistré : {path}", flush=True)
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--block", default="all", help="0 à 4, ou all")
    parser.add_argument("--n-perm", type=int, default=PER_BLOCK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", default=None, help="nom du candidat (défaut : choix imbriqué)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = args.config or chosen_config(args.model)
    print(f"{args.model} : configuration « {config} », sortie {args.out_dir}", flush=True)
    blocks = range(N_BLOCKS) if args.block == "all" else [int(args.block)]
    for block in blocks:
        run_block(args.model, block, args.out_dir, args.n_perm, config)


if __name__ == "__main__":
    main()
