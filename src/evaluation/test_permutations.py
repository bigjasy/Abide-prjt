"""Tests de la fusion des blocs de permutations (rôle 5).

    python src/evaluation/test_permutations.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.merge_permutations import merge  # noqa: E402


def _write(directory: Path, block: int, nulls, seed=None, observed=0.7, config="LR"):
    np.savez(
        directory / f"m1_block{block}.npz", null_aucs=np.asarray(nulls, dtype=float),
        seed=seed if seed is not None else block, block=block, config=config,
        observed_auc=observed, model="m1",
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # 5 blocs de 4 : 3 valeurs >= 0.7 sur 20 -> p = (3 + 1) / 21.
        for b in range(5):
            _write(d, b, [0.5, 0.55, 0.6, 0.72 if b < 3 else 0.4])
        s = merge("m1", d, n_blocks=5, expected=20)
        assert s["n_ge"] == 3 and abs(s["p_value"] - 4 / 21) < 1e-12, s["p_value"]
        print("ok  p = (nb >= observé + 1) / (N + 1)")

        (d / "m1_block4.npz").unlink()
        try:
            merge("m1", d, n_blocks=5, expected=20)
        except FileNotFoundError:
            print("ok  bloc manquant détecté")
        else:
            raise AssertionError("bloc manquant non détecté")
        assert merge("m1", d, n_blocks=5, allow_partial=True)["n_permutations"] == 16

        _write(d, 4, [0.5] * 4, seed=0)
        try:
            merge("m1", d, n_blocks=5, expected=20)
        except ValueError:
            print("ok  graine répétée détectée")
        else:
            raise AssertionError("graine répétée non détectée")
    print("Tous les tests passent.")


if __name__ == "__main__":
    main()
