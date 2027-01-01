"""Build the M2 early-fusion matrix from phenotype and sMRI tables."""
from pathlib import Path
import pandas as pd

try:
    from . import config_m2 as cfg
except ImportError:  # allows direct execution from the project root
    import config_m2 as cfg


def _read_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} introuvable: {path}\n"
            "Vérifie le nom et l'emplacement dans config_m2.py."
        )
    return pd.read_csv(path)


def _normalise_ids(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if cfg.ID_COL not in df.columns:
        # Some ABIDE structural exports use SUB_ID or Participant.
        alternatives = [c for c in ("SUB_ID", "Participant") if c in df.columns]
        if not alternatives:
            raise ValueError(f"{name}: colonne ID absente ({cfg.ID_COL}).")
        df = df.rename(columns={alternatives[0]: cfg.ID_COL})
    df = df.copy()
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str).str.strip()
    if df[cfg.ID_COL].duplicated().any():
        dup = df.loc[df[cfg.ID_COL].duplicated(), cfg.ID_COL].head().tolist()
        raise ValueError(f"{name}: IDs dupliqués, exemples: {dup}")
    return df


def build_fused_dataset(
    phenotype_path=cfg.PHENOTYPE_FILE,
    smri_path=cfg.SMRI_FILE,
    master_path=cfg.MASTER_FILE,
    folds_path=cfg.FOLDS_FILE,
    output_dir=cfg.FUSED_DATA_DIR,
):
    phenotype = _normalise_ids(_read_csv(Path(phenotype_path), "Phenotype"), "Phenotype")
    smri = _normalise_ids(_read_csv(Path(smri_path), "sMRI"), "sMRI")
    master = _normalise_ids(_read_csv(Path(master_path), "Master"), "Master")
    folds = _normalise_ids(_read_csv(Path(folds_path), "Folds"), "Folds")

    missing_m0 = [c for c in cfg.M0_FEATURES if c not in phenotype.columns]
    if missing_m0:
        raise ValueError(f"Colonnes M0 manquantes: {missing_m0}")

    # Select numeric sMRI variables only; never use diagnosis/metadata as predictors.
    excluded = set(cfg.SMRI_METADATA) | {cfg.ID_COL}
    smri_cols = [
        c for c in smri.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(smri[c])
    ]
    if not smri_cols:
        raise ValueError("Aucune variable sMRI numérique détectée.")

    if cfg.TARGET_COL not in master.columns:
        raise ValueError(f"'{cfg.TARGET_COL}' absente de master_table.csv")
    if cfg.SITE_COL not in master.columns:
        raise ValueError(f"'{cfg.SITE_COL}' absente de master_table.csv")
    if cfg.FOLD_COL not in folds.columns:
        raise ValueError(f"'{cfg.FOLD_COL}' absente de folds.csv")
    if cfg.SITE_COL not in folds.columns:
        raise ValueError(f"'{cfg.SITE_COL}' absente de folds.csv")

    # Site assignment must be identical in master_table and shared folds.
    site_check = master[[cfg.ID_COL, cfg.SITE_COL]].merge(
        folds[[cfg.ID_COL, cfg.SITE_COL]],
        on=cfg.ID_COL,
        how="inner",
        suffixes=("_master", "_folds"),
        validate="one_to_one",
    )
    mismatch = site_check[
        site_check[f"{cfg.SITE_COL}_master"].astype(str)
        != site_check[f"{cfg.SITE_COL}_folds"].astype(str)
    ]
    if not mismatch.empty:
        examples = mismatch[[cfg.ID_COL, f"{cfg.SITE_COL}_master", f"{cfg.SITE_COL}_folds"]].head().to_dict("records")
        raise ValueError(f"Les sites diffèrent entre master_table et folds.csv: {examples}")

    # Inner joins plus strict checks ensure identical subjects across modalities.
    ids = set(phenotype[cfg.ID_COL]) & set(smri[cfg.ID_COL]) & set(master[cfg.ID_COL]) & set(folds[cfg.ID_COL])
    expected = set(master[cfg.ID_COL])
    if ids != expected:
        raise ValueError(
            "Les IDs ne sont pas parfaitement alignés entre phenotype, sMRI, "
            f"master et folds. master={len(expected)}, communs={len(ids)}."
        )

    p = phenotype[[cfg.ID_COL] + cfg.M0_FEATURES]
    s = smri[[cfg.ID_COL] + smri_cols]
    m = master[[cfg.ID_COL, cfg.TARGET_COL, cfg.SITE_COL]]
    f = folds[[cfg.ID_COL, cfg.SITE_COL, cfg.FOLD_COL]]

    # Keep site/fold metadata outside the predictor matrix.
    merged = p.merge(s, on=cfg.ID_COL, validate="one_to_one")
    merged = merged.merge(m, on=cfg.ID_COL, validate="one_to_one")
    merged = merged.merge(
        f[[cfg.ID_COL, cfg.FOLD_COL]],
        on=cfg.ID_COL,
        validate="one_to_one"
    )
    if len(merged) != len(master):
        raise RuntimeError("Le nombre de sujets après fusion ne correspond pas au master.")

    feature_cols = cfg.M0_FEATURES + smri_cols
    features = merged[[cfg.ID_COL] + feature_cols]
    labels = merged[[cfg.ID_COL, cfg.TARGET_COL, cfg.SITE_COL, cfg.FOLD_COL]]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    features_path = out / "M2_early_fusion_features.csv"
    labels_path = out / "M2_metadata.csv"
    audit_path = out / "M2_audit.txt"

    features.to_csv(features_path, index=False)
    labels.to_csv(labels_path, index=False)

    with audit_path.open("w", encoding="utf-8") as fobj:
        fobj.write(f"Subjects: {len(merged)}\n")
        fobj.write(f"M0 features: {len(cfg.M0_FEATURES)}\n")
        fobj.write(f"sMRI features: {len(smri_cols)}\n")
        fobj.write(f"Total predictors: {len(feature_cols)}\n")
        fobj.write(f"Sites: {merged[cfg.SITE_COL].nunique()}\n")
        fobj.write(f"Folds: {merged[cfg.FOLD_COL].nunique()}\n")
        fobj.write("M0 columns: " + ", ".join(cfg.M0_FEATURES) + "\n")
        fobj.write("sMRI columns: " + ", ".join(smri_cols) + "\n")
        fobj.write(
            "WARNING: confirmer que ABIDE_structural_imputed.csv n'a pas été "
            "imputé globalement avant la validation LOSO.\n"
        )

    print(f"[M2] Dataset fusionné: {features.shape}")
    print(f"[M2] M0={len(cfg.M0_FEATURES)} | sMRI={len(smri_cols)}")
    print(f"[M2] Fichiers écrits dans: {out}")
    return features_path, labels_path


if __name__ == "__main__":
    build_fused_dataset()
