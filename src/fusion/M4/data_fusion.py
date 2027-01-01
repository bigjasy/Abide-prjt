"""Fusionne les caractéristiques M2 avec les connexions rs-fMRI."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.fusion.M4 import config_m4 as cfg


def _read_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{description} introuvable : {path}")
    return pd.read_csv(path, dtype={cfg.ID_COL: "string"})


def _normalise_ids(frame: pd.DataFrame, description: str) -> pd.DataFrame:
    if cfg.ID_COL not in frame.columns:
        raise ValueError(f"{description} : colonne {cfg.ID_COL} absente.")
    frame = frame.copy()
    frame[cfg.ID_COL] = frame[cfg.ID_COL].astype("string").str.strip()
    if frame[cfg.ID_COL].isna().any() or frame[cfg.ID_COL].eq("").any():
        raise ValueError(f"{description} : identifiant sujet vide.")
    if frame[cfg.ID_COL].duplicated().any():
        examples = frame.loc[frame[cfg.ID_COL].duplicated(), cfg.ID_COL].head().tolist()
        raise ValueError(f"{description} : identifiants en double, exemples : {examples}")
    return frame


def _find_fmri_file() -> Path:
    for path in (cfg.FMRI_FEATURES_FILE, cfg.FMRI_DOWNLOADS_FILE):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "features_fmri.csv introuvable. Place-le dans data/processed/ ou dans Downloads."
    )


def build_m4_dataset() -> tuple[Path, Path]:
    """Crée M4 à partir de M2 et du fichier fMRI, avec jointure stricte par ID."""

    m2 = _normalise_ids(
        _read_csv(cfg.M2_FEATURES_FILE, "Caractéristiques M2"), "Caractéristiques M2"
    )
    fmri_path = _find_fmri_file()
    fmri = _normalise_ids(_read_csv(fmri_path, "Caractéristiques rs-fMRI"), "rs-fMRI")
    metadata = _normalise_ids(
        _read_csv(cfg.M2_METADATA_FILE, "Métadonnées M2"), "Métadonnées M2"
    )

    required_metadata = {cfg.ID_COL, cfg.LABEL_COL, cfg.SITE_COL, cfg.FOLD_COL}
    missing_metadata = required_metadata - set(metadata.columns)
    if missing_metadata:
        raise ValueError(f"Colonnes absentes des métadonnées M2 : {sorted(missing_metadata)}")

    m2_features = [column for column in m2.columns if column != cfg.ID_COL]
    fmri_features = [
        column for column in fmri.columns if column.startswith(cfg.FMRI_PREFIX)
    ]
    if len(fmri_features) != cfg.EXPECTED_FMRI_FEATURES:
        raise ValueError(
            f"{len(fmri_features)} colonnes fMRI détectées; "
            f"{cfg.EXPECTED_FMRI_FEATURES} attendues."
        )
    if set(metadata.columns) & set(m2_features + fmri_features):
        raise ValueError("Une colonne de métadonnées apparaît aussi parmi les prédicteurs.")

    id_sets = {
        "M2": set(m2[cfg.ID_COL]),
        "fMRI": set(fmri[cfg.ID_COL]),
        "métadonnées": set(metadata[cfg.ID_COL]),
    }
    if not (id_sets["M2"] == id_sets["fMRI"] == id_sets["métadonnées"]):
        sizes = {name: len(ids) for name, ids in id_sets.items()}
        raise ValueError(f"Les ensembles de sujets M2/fMRI/métadonnées diffèrent : {sizes}")

    for column in m2_features:
        m2[column] = pd.to_numeric(m2[column], errors="raise")
    for column in fmri_features:
        fmri[column] = pd.to_numeric(fmri[column], errors="raise")
    # Les NaN sont gardés ici : l'imputation est ajustée par le benchmark
    # uniquement sur les sujets d'entraînement de chaque pli LOSO.
    m2_values = m2[m2_features].to_numpy(dtype=float)
    fmri_values = fmri[fmri_features].to_numpy(dtype=float)
    if np.isinf(m2_values).any():
        raise ValueError("Les caractéristiques M2 contiennent des valeurs infinies.")
    if np.isinf(fmri_values).any():
        raise ValueError("Les caractéristiques rs-fMRI contiennent des valeurs infinies.")
    m2_missing = int(np.isnan(m2_values).sum())
    fmri_missing = int(np.isnan(fmri_values).sum())

    features = m2.merge(
        fmri[[cfg.ID_COL] + fmri_features],
        on=cfg.ID_COL,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    output_metadata = metadata[
        [cfg.ID_COL, cfg.LABEL_COL, cfg.SITE_COL, cfg.FOLD_COL]
    ].copy()
    output_metadata[cfg.LABEL_COL] = pd.to_numeric(
        output_metadata[cfg.LABEL_COL], errors="raise"
    ).astype(int)
    if set(output_metadata[cfg.LABEL_COL].unique()) != {0, 1}:
        raise ValueError("label doit coder 0=contrôle et 1=TSA.")

    cfg.M4_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(cfg.M4_FEATURES_FILE, index=False)
    output_metadata.to_csv(cfg.M4_METADATA_FILE, index=False)

    with cfg.M4_AUDIT_FILE.open("w", encoding="utf-8") as file:
        file.write(f"Sujets : {len(features)}\n")
        file.write(f"Prédicteurs hérités de M2 : {len(m2_features)}\n")
        file.write(f"Prédicteurs rs-fMRI : {len(fmri_features)}\n")
        file.write(f"Total des prédicteurs M4 : {len(m2_features) + len(fmri_features)}\n")
        file.write(f"Valeurs manquantes M2 (imputées par pli) : {m2_missing}\n")
        file.write(f"Valeurs manquantes rs-fMRI (imputées par pli) : {fmri_missing}\n")
        file.write(f"Sites : {output_metadata[cfg.SITE_COL].nunique()}\n")
        file.write(f"Plis partagés : {output_metadata[cfg.FOLD_COL].nunique()}\n")
        file.write(f"Fichier fMRI source : {fmri_path.name}\n")
        file.write("Fusion : jointure one-to-one sur subject_id.\n")
        file.write("label/site/fold restent dans M4_metadata.csv, hors prédicteurs.\n")

    print(
        f"[M4] {len(features)} sujets | M2={len(m2_features)} | "
        f"rs-fMRI={len(fmri_features)} | total={len(m2_features) + len(fmri_features)}"
    )
    print(f"[M4] Caractéristiques : {cfg.M4_FEATURES_FILE}")
    print(f"[M4] Métadonnées : {cfg.M4_METADATA_FILE}")
    return cfg.M4_FEATURES_FILE, cfg.M4_METADATA_FILE
