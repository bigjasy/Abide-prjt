"""Effet de site : peut-on reconnaître le site d'un sujet à partir de ses images ? (rôle 5)

Si oui, un classifieur TSA peut apprendre des différences de scanner plutôt que
de diagnostic : c'est pour cela que tout le projet valide en leave-site-out.

Ici le but n'est pas le diagnostic : on prédit le site (18 classes) par
validation croisée stratifiée à 5 plis (chaque site est présent dans chaque pli).
Comparaison sans et avec ComBat, ajusté sur les plis d'entraînement seulement
(``neuroHarmonize`` ; les sites du test sont connus du modèle ComBat ici).
Hasard : 1/18 = 0.056 de balanced accuracy.

Usage :
    python src/interpretation/site_effect.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.role5_models import FOLDS, PROCESSED, RESULTS  # noqa: E402

warnings.filterwarnings("ignore")
FIGURES = ROOT / "rapport" / "figures"
SETS = {
    "sMRI (796)": PROCESSED / "features_smri.csv",
    "fMRI (19 900)": PROCESSED / "features_fmri.csv",
}
N_PCA = 200  # fMRI : réduction ajustée dans le pli, pour que la régression reste rapide


def site_accuracy(path: Path, combat: bool, seed: int = 0) -> float:
    from neuroHarmonize import harmonizationApply, harmonizationLearn

    features = pd.read_csv(path, dtype={"subject_id": str})
    sites = pd.read_csv(FOLDS, dtype={"subject_id": str}).set_index("subject_id").loc[
        features.subject_id, "site"].to_numpy()
    X = features.iloc[:, 1:].to_numpy(dtype=float)
    pred = np.empty(len(sites), dtype=object)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, sites):
        scaler = StandardScaler().fit(X[train])
        A, B = scaler.transform(X[train]), scaler.transform(X[test])
        if combat:
            model, A = harmonizationLearn(A, pd.DataFrame({"SITE": sites[train]}))
            B = harmonizationApply(B, pd.DataFrame({"SITE": sites[test]}), model)
        if X.shape[1] > 2 * N_PCA:
            pca = PCA(N_PCA, random_state=seed).fit(A)
            A, B = pca.transform(A), pca.transform(B)
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(A, sites[train])
        pred[test] = clf.predict(B)
    return float(balanced_accuracy_score(sites, pred.astype(str)))


def main() -> None:
    rows = []
    for name, path in SETS.items():
        if not path.is_file():
            print(f"{path.name} absent : ignoré")
            continue
        for combat in (False, True):
            acc = site_accuracy(path, combat)
            rows.append({"features": name, "combat": combat, "balanced_accuracy": acc})
            print(f"{name:14s} ComBat={combat!s:5s} balanced accuracy du site = {acc:.3f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "site_effect.csv", index=False)
    _plot(table, FIGURES / "effet_site.png")


def _plot(table: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    names = list(dict.fromkeys(table.features))
    x = np.arange(len(names))
    for k, (combat, color) in enumerate(((False, "#7f8c8d"), (True, "#2980b9"))):
        sub = table[table.combat == combat].set_index("features").reindex(names)
        ax.bar(x + (k - 0.5) * 0.38, sub.balanced_accuracy, 0.38, color=color,
               label="avec ComBat" if combat else "sans harmonisation")
    ax.axhline(1 / 18, color="black", ls=":", lw=0.8, label="hasard (1/18)")
    ax.set_xticks(x, names)
    ax.set_ylabel("balanced accuracy (site)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Reconnaître le site à partir des images")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
