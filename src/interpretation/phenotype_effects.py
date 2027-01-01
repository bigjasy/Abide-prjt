"""Effet de l'âge, du sexe et du QI (rôle 5).

1. Différences de groupe TSA / témoin sur les 856 sujets (descriptif).
2. Coefficients de la régression logistique M0 dans les plis externes
   où elle a été retenue (variables standardisées : odds ratio par écart-type).

Usage :
    python src/interpretation/phenotype_effects.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data" / "processed" / "master_table.csv"
RESULTS = ROOT / "results" / "role5"
FIGURES = ROOT / "rapport" / "figures"
TABLES = ROOT / "rapport" / "tables"
LABELS = {"age": "Âge (ans)", "sex": "Sexe (1 = femme)", "fiq": "QI total (FIQ)"}


def group_differences(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    asd, ctl = master[master.label == 1], master[master.label == 0]
    for var in ("age", "fiq", "mean_fd"):
        a, c = asd[var].dropna(), ctl[var].dropna()
        t, p = stats.ttest_ind(a, c, equal_var=False)
        d = (a.mean() - c.mean()) / np.sqrt((a.var(ddof=1) + c.var(ddof=1)) / 2)
        k = 3 if var == "mean_fd" else 1
        rows.append({"variable": var, "asd": f"{a.mean():.{k}f} ± {a.std():.{k}f}",
                     "control": f"{c.mean():.{k}f} ± {c.std():.{k}f}", "effect": d,
                     "test": "Welch t", "p": p})
    table = pd.crosstab(master.label, master.sex)
    chi2, p, _, _ = stats.chi2_contingency(table)
    rows.append({"variable": "sex", "asd": f"{asd.sex.mean():.1%} femmes",
                 "control": f"{ctl.sex.mean():.1%} femmes",
                 "effect": np.sqrt(chi2 / len(master)), "test": "khi2 (V de Cramér)", "p": p})
    return pd.DataFrame(rows)


def m0_coefficients() -> pd.DataFrame | None:
    path = RESULTS / "nested_m0_interpretation.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    if "coef" not in data:
        return None
    coef = data["coef"].astype(float)
    keep = ~np.isnan(coef).all(axis=1)
    coef = coef[keep]
    names = data["feature_names"].astype(str)
    return pd.DataFrame({
        "variable": names,
        "n_folds": int(keep.sum()),
        "mean_coef": coef.mean(axis=0),
        "sd_coef": coef.std(axis=0, ddof=1),
        "odds_ratio_per_sd": np.exp(coef.mean(axis=0)),
        "same_sign": (np.sign(coef) == np.sign(coef.mean(axis=0))).mean(axis=0),
    })


def plot_distributions(master: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, var in zip(axes, ("age", "fiq")):
        for label, color, name in ((0, "#7f8c8d", "Témoin"), (1, "#c0392b", "TSA")):
            values = master.loc[master.label == label, var].dropna()
            ax.hist(values, bins=30, alpha=0.6, color=color, label=f"{name} (n={len(values)})")
        ax.set_xlabel(LABELS[var])
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Nombre de sujets")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_latex(diff: pd.DataFrame, coefs: pd.DataFrame | None) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    coef_by_var = coefs.set_index("variable") if coefs is not None else None
    lines = []
    names = {"age": "Âge", "fiq": "QI total", "mean_fd": "Mouvement moyen (mm)", "sex": "Sexe"}
    for r in diff.itertuples():
        p = "$<$0.001" if r.p < 0.001 else f"{r.p:.3f}"
        or_ = "--"
        if coef_by_var is not None and r.variable in coef_by_var.index:
            c = coef_by_var.loc[r.variable]
            or_ = f"{c.odds_ratio_per_sd:.2f} ({c.same_sign:.0%})".replace("%", "\\%")
        lines.append(f"{names[r.variable]} & {r.asd.replace('%', chr(92) + '%')} & "
                     f"{r.control.replace('%', chr(92) + '%')} & {r.effect:.2f} & {p} & {or_} \\\\")
    (TABLES / "phenotype.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    master = pd.read_csv(MASTER)
    diff = group_differences(master)
    coefs = m0_coefficients()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    diff.to_csv(RESULTS / "phenotype_group_differences.csv", index=False)
    if coefs is not None:
        coefs.to_csv(RESULTS / "phenotype_m0_coefficients.csv", index=False)
    plot_distributions(master, FIGURES / "phenotype_distributions.png")
    write_latex(diff, coefs)
    print(diff)
    print(coefs)


if __name__ == "__main__":
    main()
