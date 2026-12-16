"""Point d'entrée du workflow M4 : fusion puis recherche d'hyperparamètres."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.M4.data_fusion import build_m4_dataset
from src.fusion.M4.tune_m4 import run_hyperparameter_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Workflow de fusion et de benchmark M4")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Reconstruire le CSV M4 depuis M2 et features_fmri.csv.",
    )
    args = parser.parse_args()

    from src.fusion.M4 import config_m4 as cfg

    if args.rebuild or not cfg.M4_FEATURES_FILE.is_file() or not cfg.M4_METADATA_FILE.is_file():
        build_m4_dataset()
    else:
        print(f"[M4] Réutilisation du dataset existant : {cfg.M4_FEATURES_FILE}")
    run_hyperparameter_search()


if __name__ == "__main__":
    main()
