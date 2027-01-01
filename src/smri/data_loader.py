"""Chargement et validation du jeu de donnees sMRI ABIDE."""
import numpy as np
import pandas as pd
from .config import DATA_PATH, OUTPUT_DIR, SITE_COL, TARGET_COL, TSA_LABEL, CONTROL_LABEL, FORCE_FEATURE_COLUMNS, EXCLUDED_COLUMNS


def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Colonne {description} introuvable. Noms essayes : {candidates}."
    )


def detect_features(df, site_col, target_col):
    if FORCE_FEATURE_COLUMNS is not None:
        missing = [c for c in FORCE_FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Features forcees absentes : {missing[:20]}")
        features = list(FORCE_FEATURE_COLUMNS)
    else:
        excluded = set(EXCLUDED_COLUMNS) | {site_col, target_col}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features = [c for c in numeric_cols if c not in excluded]
    if not features:
        raise ValueError("Aucune feature numerique detectee.")
    return features


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}\n"
            "Place ABIDE_structural_imputed.csv dans data/processed/."
        )

    print("=" * 75)
    print("CHARGEMENT DU DATASET ABIDE")
    print("=" * 75)
    print("Fichier :", DATA_PATH.resolve())
    df = pd.read_csv(DATA_PATH)
    print("Dimensions initiales :", df.shape)

    site_col = find_column(df, [SITE_COL, "site", "Site", "SITE"], "site")
    target_col = find_column(df, [TARGET_COL, "diagnosis", "Diagnosis", "DX"], "diagnostic")
    df = df.dropna(subset=[site_col, target_col]).copy()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df[df[target_col].isin([TSA_LABEL, CONTROL_LABEL])].copy()
    df[site_col] = df[site_col].astype(str)

    features = detect_features(df, site_col, target_col)
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    features = [c for c in features if df[c].notna().any()]

    print("Dimensions apres filtrage :", df.shape)
    print("Nombre de sites :", df[site_col].nunique())
    print("Nombre de features :", len(features))
    print("Repartition DX_GROUP :")
    print(df[target_col].value_counts().sort_index())

    if len(features) != 801:
        print(f"ATTENTION : {len(features)} features detectees au lieu de 800.")
    else:
        print("OK : les 800 features morphometriques ont ete detectees.")

    pd.DataFrame({"Feature": features}).to_csv(
        OUTPUT_DIR / "feature_columns_used.csv", index=False
    )
    return df, features, site_col, target_col
