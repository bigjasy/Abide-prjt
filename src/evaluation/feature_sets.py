"""Jeux de caractéristiques au format commun (rôle 5).

Chaque fichier : une ligne par sujet, première colonne ``subject_id``.

- ``features_phenotype.csv`` : âge, sexe, QI (déjà fourni par le rôle 1).
- ``features_smri.csv``      : 800 mesures FreeSurfer (rôle 2).
- ``features_fmri.csv``      : 19 900 connexions CC200 (rôle 3).
- ``features_m2.csv``        : phénotype + sMRI (rôle 4, M2).
- ``features_m4.csv``        : phénotype + sMRI + fMRI (rôle 4, M4).
- ``features_motion.csv``    : mouvement moyen seul (contrôle de confusion, pas un modèle).

Aucune imputation ni standardisation ici : elles se font dans les plis.

Usage :
    python src/evaluation/feature_sets.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MASTER = PROCESSED / "master_table.csv"
FOLDS = PROCESSED / "folds.csv"
PHENOTYPE = PROCESSED / "features_phenotype.csv"
STRUCTURAL = PROCESSED / "ABIDE_structural_imputed.csv"
FMRI = PROCESSED / "features_fmri.csv"
SMRI = PROCESSED / "features_smri.csv"
M2 = PROCESSED / "features_m2.csv"
M4 = PROCESSED / "features_m4.csv"
MOTION = PROCESSED / "features_motion.csv"

# Colonnes du fichier sMRI qui ne sont pas des mesures cérébrales.
SMRI_METADATA = {
    "Participant", "SUB_ID", "Diagnosis", "DX_GROUP", "Age", "Sex", "SITE_ID", "fiq",
    "subject_id", "site", "fold", "label", "y_binary",
}


def subject_order() -> list[str]:
    return pd.read_csv(FOLDS)["subject_id"].astype(str).tolist()


def build_smri(structural: Path = STRUCTURAL) -> pd.DataFrame:
    raw = pd.read_csv(structural)
    columns = [
        c for c in raw.columns
        if c not in SMRI_METADATA and pd.api.types.is_numeric_dtype(raw[c])
    ]
    # Les 4 hypo-intensités (aseg) valent 0 chez tous les sujets : aucune
    # information, et ComBat divise par leur variance nulle. Ce filtre ne
    # regarde ni le diagnostic ni le site (le rôle 2 fait de même : 800 -> 796).
    constant = [c for c in columns if raw[c].nunique(dropna=True) <= 1]
    columns = [c for c in columns if c not in constant]
    ids = raw["Participant"].astype(str).str.strip().rename("subject_id")
    frame = pd.concat([ids, raw.loc[:, columns]], axis=1)
    return _strict_align(frame, "sMRI")


def build_phenotype() -> pd.DataFrame:
    frame = pd.read_csv(PHENOTYPE, dtype={"subject_id": str})
    return _strict_align(frame, "phénotype")


def load_fmri(path: Path = FMRI) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} introuvable (fichier du rôle 3, hors Git).")
    frame = pd.read_csv(path, dtype={"subject_id": str})
    return _strict_align(frame, "fMRI")


def fuse(*frames: pd.DataFrame) -> pd.DataFrame:
    """Jointure stricte par subject_id ; refuse les colonnes en double."""
    fused = frames[0]
    for frame in frames[1:]:
        clash = (set(fused.columns) & set(frame.columns)) - {"subject_id"}
        if clash:
            raise ValueError(f"Colonnes en double : {sorted(clash)[:5]}")
        fused = fused.merge(frame, on="subject_id", how="inner", validate="one_to_one")
    return _strict_align(fused, "fusion")


def _strict_align(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    order = subject_order()
    if frame["subject_id"].duplicated().any():
        raise ValueError(f"{name} : subject_id en double.")
    missing = set(order) - set(frame["subject_id"])
    if missing:
        raise ValueError(f"{name} : {len(missing)} sujets manquants, ex. {sorted(missing)[:3]}")
    positions = pd.Index(frame["subject_id"]).get_indexer(order)
    return frame.iloc[positions].reset_index(drop=True)


def main() -> None:
    phenotype = build_phenotype()
    motion = pd.read_csv(MASTER, dtype={"subject_id": str})[["subject_id", "mean_fd"]]
    _strict_align(motion, "mouvement").to_csv(MOTION, index=False)
    smri = build_smri()
    smri.to_csv(SMRI, index=False)
    m2 = fuse(phenotype, smri)
    m2.to_csv(M2, index=False)
    print(f"{SMRI.name} : {smri.shape[1] - 1} variables")
    print(f"{M2.name} : {m2.shape[1] - 1} variables")
    if FMRI.is_file():
        m4 = fuse(m2, load_fmri())
        m4.to_csv(M4, index=False, float_format="%.6g")
        print(f"{M4.name} : {m4.shape[1] - 1} variables")
    else:
        print(f"{FMRI.name} absent : {M4.name} non construit.")


if __name__ == "__main__":
    main()
