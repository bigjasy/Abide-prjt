from pathlib import Path

# Project root = dossier contenant data/ et src/
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
PHENOTYPE_FILE = DATA_DIR / "features_phenotype.csv"
SMRI_FILE = DATA_DIR / "ABIDE_structural_imputed.csv"
MASTER_FILE = DATA_DIR / "master_table.csv"
FOLDS_FILE = DATA_DIR / "folds.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "M2"
FUSED_DATA_DIR = DATA_DIR / "M2"

ID_COL = "subject_id"
TARGET_COL = "label"
SITE_COL = "site"
FOLD_COL = "fold"

M0_FEATURES = ["age", "sex", "fiq"]

# Metadata columns excluded from the 800 sMRI predictors.
SMRI_METADATA = {
    "Participant", "SUB_ID", "Diagnosis", "DX_GROUP", "Age", "Sex",
    "SITE_ID", "subject_id", "site", "fold", "label", "target"
}

RANDOM_STATE = 42
N_BOOTSTRAP = 1000
