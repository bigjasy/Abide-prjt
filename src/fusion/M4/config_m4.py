"""Chemins et paramètres communs au pipeline M4."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# M2 contient déjà les variables phénotype et sMRI.
M2_FEATURES_FILE = DATA_DIR / "M2" / "M2_early_fusion_features.csv"
M2_METADATA_FILE = DATA_DIR / "M2" / "M2_metadata.csv"

# Le fichier fourni peut être copié dans data/processed ou rester dans Downloads.
FMRI_FEATURES_FILE = DATA_DIR / "features_fmri.csv"
FMRI_DOWNLOADS_FILE = Path.home() / "Downloads" / "features_fmri.csv"

M4_DATA_DIR = DATA_DIR / "M4"
M4_FEATURES_FILE = M4_DATA_DIR / "M4_early_fusion_features.csv"
M4_METADATA_FILE = M4_DATA_DIR / "M4_metadata.csv"
M4_AUDIT_FILE = M4_DATA_DIR / "M4_audit.txt"

RESULTS_DIR = PROJECT_ROOT / "results" / "M4"

ID_COL = "subject_id"
LABEL_COL = "label"
SITE_COL = "site"
FOLD_COL = "fold"
FMRI_PREFIX = "fc_"
EXPECTED_FMRI_FEATURES = 19_900

RANDOM_STATE = 42
N_BOOTSTRAP = 300
N_SELECTED_FEATURES = 500
