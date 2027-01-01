from pathlib import Path
import pandas as pd

BASE_FEATURES = ["age", "sex", "fiq"]

def load_m0_dataset(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "processed"
    paths = {
        "features": data_dir / "features_phenotype.csv",
        "master": data_dir / "master_table.csv",
        "folds": data_dir / "folds.csv",
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")

    features = pd.read_csv(paths["features"])
    master = pd.read_csv(paths["master"])
    folds = pd.read_csv(paths["folds"])

    requirements = [
        ("features_phenotype.csv", features, {"subject_id", *BASE_FEATURES}),
        ("master_table.csv", master, {"subject_id", "label"}),
        ("folds.csv", folds, {"subject_id", "site", "fold"}),
    ]
    for name, frame, required in requirements:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: colonnes manquantes : {sorted(missing)}")
        if frame["subject_id"].duplicated().any():
            raise ValueError(f"{name}: subject_id contient des doublons.")

    data = (
        features[["subject_id", *BASE_FEATURES]]
        .merge(master[["subject_id", "label"]], on="subject_id",
               how="inner", validate="one_to_one")
        .merge(folds[["subject_id", "site", "fold"]], on="subject_id",
               how="inner", validate="one_to_one")
    )

    if len(data) != len(features) or len(data) != len(master) or len(data) != len(folds):
        raise ValueError("Les trois CSV doivent contenir exactement les mêmes sujets.")
    if data["label"].isna().any() or not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError("label doit être binaire : 0=témoin, 1=TSA.")
    if data[["site", "fold"]].isna().any().any():
        raise ValueError("site/fold contient des valeurs manquantes.")
    if data.groupby("site")["fold"].nunique().max() != 1:
        raise ValueError("Un site correspond à plusieurs folds.")
    if data.groupby("fold")["site"].nunique().max() != 1:
        raise ValueError("Un fold contient plusieurs sites.")

    for col in BASE_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.sort_values(["fold", "subject_id"]).reset_index(drop=True)
