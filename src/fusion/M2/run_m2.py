"""One-command M2 workflow. Supports module and direct-file execution."""
from pathlib import Path
import sys

# When launched as `python src/fusion/M2/run_m2.py`, Python does not know
# the package context. Add the project root and import through the package.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.M2.data_fusion import build_fused_dataset
from src.fusion.M2.evaluation_m2 import run_m2_evaluation


def main():
    build_fused_dataset()
    run_m2_evaluation()


if __name__ == "__main__":
    main()
