"""Quelles mesures FreeSurfer portent la prédiction sMRI ? (rôle 5)

Importance par permutation : dans chaque pli externe, on mélange une variable
dans le site tenu à l'écart et on mesure la baisse d'AUC du modèle des 17
autres sites (``results/role5/nested_<modèle>_interpretation.npz``).
Moyenne pondérée par l'effectif du site. Rien n'est réajusté.

Avec des variables très corrélées (épaisseur / volume d'une même région),
l'importance se répartit entre elles : on regroupe aussi par type de mesure.

Usage :
    python src/interpretation/smri_importance.py [--model smri]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "role5"
FIGURES = ROOT / "rapport" / "figures"
TABLES = ROOT / "rapport" / "tables"


def measure_type(name: str) -> str:
    lowered = name.lower()
    if name in ("age", "sex", "fiq"):
        return "phénotype"
    if lowered.startswith("aseg") or not lowered.startswith(("lh_", "rh_")):
        return "sous-cortical / global"
    for key, label in (("thickness", "épaisseur"), ("area", "surface"), ("volume", "volume"),
                       ("curvind", "courbure"), ("foldind", "plissement")):
        if key in lowered:
            return label
    return "autre"


def short_name(name: str) -> str:
    name = re.sub(r"^(lh|rh)_aparc(\.|_)?(a2009s_)?table_(thickness|area|volume(_1)?)_", "", name)
    return name.replace("aseg_table_", "")


def importance_table(data) -> pd.DataFrame:
    names = data["feature_names"].astype(str)
    drops = data["auc_drop"].astype(float)
    weights = data["n_test"].astype(float)
    valid = ~np.isnan(drops).all(axis=1)
    w = weights[valid] / weights[valid].sum()
    mean = np.nansum(drops[valid] * w[:, None], axis=0)
    positive = np.nanmean(drops[valid] > 0, axis=0)
    table = pd.DataFrame({
        "feature": names,
        "short": [short_name(n) for n in names],
        "type": [measure_type(n) for n in names],
        "auc_drop": mean,
        "sd_across_sites": np.nanstd(drops[valid], axis=0, ddof=1),
        "frac_sites_positive": positive,
    })
    if "coef" in data and not np.isnan(data["coef"]).all():
        table["mean_coef"] = np.nanmean(data["coef"], axis=0)
    return table.sort_values("auc_drop", ascending=False).reset_index(drop=True)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_top(table: pd.DataFrame, title: str, path: Path, n: int = 20) -> None:
    plt = _plt()
    top = table.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    colors = ["#c0392b" if c > 0 else "#2c7bb6" for c in top.get("mean_coef", pd.Series(0, index=top.index))]
    ax.barh(range(n), top.auc_drop * 100, color=colors if "mean_coef" in top else "#e67e22")
    ax.set_yticks(range(n), top.short, fontsize=6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("baisse d'AUC quand la variable est mélangée (points ×100)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_types(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    plt = _plt()
    grouped = table.groupby("type").agg(n=("feature", "size"), total=("auc_drop", "sum"),
                                         mean=("auc_drop", "mean"))
    grouped = grouped.sort_values("total")
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ax.barh(grouped.index, grouped.total * 100, color="#e67e22")
    for y, (t, n) in enumerate(zip(grouped.total, grouped.n)):
        ax.text(t * 100, y, f"  {n} var.", va="center", fontsize=6)
    ax.set_xlabel("somme des baisses d'AUC (×100)")
    ax.set_title("Importance par type de mesure")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return grouped.reset_index()


def write_latex(table: pd.DataFrame, path: Path, n: int = 10) -> None:
    lines = []
    for r in table.head(n).itertuples():
        coef = f"{r.mean_coef:+.3f}" if hasattr(r, "mean_coef") and np.isfinite(r.mean_coef) else "--"
        lines.append(
            f"\\texttt{{{r.short.replace('_', chr(92) + '_')}}} & {r.type} & "
            f"{r.auc_drop * 100:.2f} & {r.frac_sites_positive * 100:.0f}\\% & {coef} \\\\"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smri")
    args = parser.parse_args()
    data = np.load(RESULTS / f"nested_{args.model}_interpretation.npz")
    if "auc_drop" not in data:
        raise RuntimeError("Pas d'importance par permutation pour ce modèle.")
    table = importance_table(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"importance_{args.model}.csv", index=False)
    plot_top(table, f"20 variables les plus utiles ({args.model}, permutation dans le site test)",
             FIGURES / f"importance_{args.model}.png")
    types = plot_types(table, FIGURES / f"importance_{args.model}_types.png")
    types.to_csv(RESULTS / f"importance_{args.model}_types.csv", index=False)
    write_latex(table, TABLES / f"importance_{args.model}.tex")
    print(table.head(15)[["feature", "type", "auc_drop", "frac_sites_positive"]])
    print(types)


if __name__ == "__main__":
    main()
