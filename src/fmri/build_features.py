"""Construit data/processed/features_fmri.csv à partir des séries CC200.

Pour chacun des 856 sujets de folds.csv / master_table.csv :
1. Calcule la matrice de connectivité fonctionnelle (corrélation de Pearson 200x200).
   Les régions à variance nulle (signal constant) donnent une corrélation de 0.0
   afin d'éviter tout NaN.
2. Applique la transformation de Fisher (arctanh) sur les corrélations bornées.
3. Extrait le triangle supérieur strict (19 900 paires de régions).
4. Sauvegarde dans data/processed/features_fmri.csv avec subject_id en 1ère colonne.

Usage :
    .\\.venv\\Scripts\\python.exe src/fmri/build_features.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PKL = ROOT / "data" / "raw" / "abide_cc200_timeseries.pkl"
FOLDS_CSV = ROOT / "data" / "processed" / "folds.csv"
MASTER_CSV = ROOT / "data" / "processed" / "master_table.csv"
OUT_CSV = ROOT / "data" / "processed" / "features_fmri.csv"

N_ROIS = 200


def fisher_z_connectivity(timeseries: np.ndarray) -> np.ndarray:
    """Retourne le triangle supérieur Fisher-z de la matrice de corrélation."""
    ts = np.asarray(timeseries, dtype=np.float64)
    if ts.ndim != 2 or ts.shape[1] != N_ROIS:
        raise ValueError(f"Forme inattendue : {ts.shape}, attendu (T, {N_ROIS}).")

    centered = ts - ts.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    denom = np.outer(norms, norms)

    cov = centered.T @ centered
    corr = np.zeros((N_ROIS, N_ROIS), dtype=np.float64)
    valid = denom > 0.0
    corr[valid] = cov[valid] / denom[valid]

    tri_i, tri_j = np.triu_indices(N_ROIS, k=1)
    vec = np.clip(corr[tri_i, tri_j], -0.9999, 0.9999)
    return np.arctanh(vec).astype(np.float32)


def main() -> None:
    if not RAW_PKL.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {RAW_PKL}")

    folds = pd.read_csv(FOLDS_CSV)
    master = pd.read_csv(MASTER_CSV)
    subject_ids = folds["subject_id"].astype(str).tolist()
    if set(subject_ids) != set(master["subject_id"].astype(str)):
        raise RuntimeError("Incohérence entre folds.csv et master_table.csv.")

    with RAW_PKL.open("rb") as handle:
        series_by_id: dict[str, np.ndarray] = pickle.load(handle)

    n_features = N_ROIS * (N_ROIS - 1) // 2
    matrix = np.empty((len(subject_ids), n_features), dtype=np.float32)

    zero_roi_subjects = 0
    for idx, sid in enumerate(subject_ids):
        if sid not in series_by_id:
            raise KeyError(f"Sujet absent de {RAW_PKL.name} : {sid}")
        ts = np.asarray(series_by_id[sid])
        if np.any(np.std(ts, axis=0) == 0):
            zero_roi_subjects += 1
        matrix[idx] = fisher_z_connectivity(ts)

    if not np.isfinite(matrix).all():
        raise RuntimeError("Des valeurs non finies ont été produites.")

    columns = [f"fc_{i}" for i in range(n_features)]
    df = pd.DataFrame(matrix, columns=columns)
    df.insert(0, "subject_id", subject_ids)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, float_format="%.6f")

    size_mb = OUT_CSV.stat().st_size / (1024 * 1024)
    print(f"Sauvegardé : {OUT_CSV}")
    print(f"Sujets : {len(df)} | Features : {n_features}")
    print(f"Sujets avec >=1 ROI constante (gérée à 0.0) : {zero_roi_subjects}")
    print(f"Taille du CSV : {size_mb:.1f} Mo")


if __name__ == "__main__":
    main()
