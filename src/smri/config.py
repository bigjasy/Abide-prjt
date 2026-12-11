"""Configuration centrale des analyses sMRI ABIDE."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# config.py est dans <projet>/src/smri/ : parents[2] = racine du projet.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ABIDE_structural_imputed.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "ABIDE_800_features_EDA"
FIG_DIR = OUTPUT_DIR / "figures"
HIST_DIR = FIG_DIR / "histograms_top_features"
BOX_DIAG_DIR = FIG_DIR / "boxplots_diagnosis"
BOX_SITE_DIR = FIG_DIR / "boxplots_sites"

SITE_COL = "SITE_ID"
TARGET_COL = "DX_GROUP"
TSA_LABEL = 1
CONTROL_LABEL = 2
TOP_N_PLOTS = 20
TOP_N_BOX_DIAGNOSIS = 12
TOP_N_BOX_SITES = 12
TOP_N_CORRELATION = 40
FORCE_FEATURE_COLUMNS = None
EXCLUDED_COLUMNS = {
    "Participant", "SUB_ID", "Diagnosis", "DX_GROUP", "Age",
    "Sex", "SITE_ID", "subject_id", "site", "fold", "y_binary"
}

for folder in (OUTPUT_DIR, FIG_DIR, HIST_DIR, BOX_DIAG_DIR, BOX_SITE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 180)
