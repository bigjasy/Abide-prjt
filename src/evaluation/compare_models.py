"""Compare les modèles sur leurs prédictions imbriquées (rôle 5).

Toutes les prédictions portent sur les mêmes 856 sujets, chacun prédit une
seule fois par un modèle qui n'a jamais vu son site : les comparaisons sont
appariées.

- DeLong apparié (différence d'AUC) + correction de Holm sur les paires.
- Bootstrap apparié de la différence d'AUC (IC 95 %).
- Métriques au seuil choisi dans la boucle interne (Youden) et au seuil 0.5.
- Calibration (Brier, courbe), AUC par site (forest plot), sous-groupes.

Usage :
    python src/evaluation/compare_models.py
Sorties : results/role5/compare_*.csv, rapport/figures/*.png, rapport/tables/*.tex
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.role5_models import MASTER, MODELS, PREDICTIONS, RESULTS  # noqa: E402

FIGURES = ROOT / "rapport" / "figures"
TABLES = ROOT / "rapport" / "tables"
N_BOOT = 2000
SEED = 0
PAIRS = [
    ("m1", "m0"),
    ("smri", "m0"),
    ("smri_combat", "smri"),
    ("m2", "m0"),
    ("m2", "smri"),
    ("m1", "m2"),
    ("m4", "m1"),
    ("m4", "m2"),
    ("m1", "motion"),
]
COLORS = {
    "m0": "#7f8c8d", "smri": "#e67e22", "smri_combat": "#d35400",
    "m1": "#2980b9", "m2": "#27ae60", "m4": "#8e44ad", "motion": "#bdc3c7",
}


# ---------------------------------------------------------------- statistiques
def delong_paired(y, s1, s2) -> tuple[float, float, float, float]:
    """Retourne AUC1, AUC2, z, p (bilatéral) — DeLong et al. 1988."""
    y = np.asarray(y).astype(bool)
    v10, v01, aucs = [], [], []
    for s in (np.asarray(s1), np.asarray(s2)):
        pos, neg = s[y], s[~y]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        v10.append(psi.mean(axis=1))
        v01.append(psi.mean(axis=0))
        aucs.append(psi.mean())
    s10 = np.cov(np.vstack(v10))
    s01 = np.cov(np.vstack(v01))
    cov = s10 / y.sum() + s01 / (~y).sum()
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * norm.sf(abs(z)))


def paired_bootstrap(y, s1, s2, n=N_BOOT, seed=SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size < 2:
            continue
        diffs.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_auc(y, s, n=1000, seed=SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            values.append(roc_auc_score(y[idx], s[idx]))
    if not values:
        return float("nan"), float("nan")
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def threshold_metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    sens = float(((pred == 1) & (y == 1)).sum() / (y == 1).sum())
    spec = float(((pred == 0) & (y == 0)).sum() / (y == 0).sum())
    return {"sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2}


# ---------------------------------------------------------------- chargement
def load_predictions() -> dict[str, pd.DataFrame]:
    master = pd.read_csv(MASTER, dtype={"subject_id": str})
    out = {}
    for model in MODELS:
        path = PREDICTIONS / f"nested_{model}_predictions.csv"
        if path.is_file():
            pred = pd.read_csv(path, dtype={"subject_id": str})
            pred = pred.merge(master[["subject_id", "age", "sex", "fiq", "mean_fd"]], on="subject_id")
            out[model] = pred.sort_values("subject_id").reset_index(drop=True)
    if not out:
        raise FileNotFoundError("Aucune prédiction imbriquée : lancer run_nested.py.")
    ids = {tuple(p["subject_id"]) for p in out.values()}
    if len(ids) != 1:
        raise RuntimeError("Les modèles ne portent pas sur les mêmes sujets.")
    return out


# ---------------------------------------------------------------- tableaux
def model_table(preds) -> pd.DataFrame:
    rows = []
    for model, p in preds.items():
        summary = json.loads((RESULTS / f"nested_{model}_summary.json").read_text("utf-8"))
        at_inner = threshold_metrics(p.y_true, p.y_pred)
        at_half = threshold_metrics(p.y_true, (p.y_score >= 0.5).astype(int))
        per_site = pd.read_csv(RESULTS / f"nested_{model}_per_site.csv")
        rows.append({
            "model": model,
            "label": MODELS[model]["label"],
            "n_features": summary["n_features"],
            "auc": roc_auc_score(p.y_true, p.y_score),
            "ci_low": summary["ci_low"],
            "ci_high": summary["ci_high"],
            "median_site_auc": per_site.auc.median(),
            "pr_auc": average_precision_score(p.y_true, p.y_score),
            "brier": brier_score_loss(p.y_true, p.y_score),
            **{f"{k}_inner": v for k, v in at_inner.items()},
            **{f"{k}_0.5": v for k, v in at_half.items()},
            "most_chosen": max(summary["chosen_counts"], key=summary["chosen_counts"].get),
            "chosen_counts": summary["chosen_counts"],
        })
    return pd.DataFrame(rows)


def comparison_table(preds) -> pd.DataFrame:
    rows = []
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        y = preds[a].y_true.to_numpy()
        auc_a, auc_b, z, p = delong_paired(y, preds[a].y_score, preds[b].y_score)
        low, high = paired_bootstrap(y, preds[a].y_score, preds[b].y_score)
        rows.append({"a": a, "b": b, "auc_a": auc_a, "auc_b": auc_b, "delta": auc_a - auc_b,
                     "boot_low": low, "boot_high": high, "z": z, "p_delong": p})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table.p_delong)
    return table


def subgroup_table(preds) -> pd.DataFrame:
    any_pred = next(iter(preds.values()))
    sites_with_women = set(any_pred.loc[any_pred.sex == 1, "site"])
    low_fd, high_fd = np.quantile(any_pred.mean_fd, [1 / 3, 2 / 3])
    groups = {
        "Hommes": lambda p: p.sex == 0,
        "Femmes": lambda p: p.sex == 1,
        "Hommes (sites avec femmes)": lambda p: (p.sex == 0) & p.site.isin(sites_with_women),
        "Enfants (< 12 ans)": lambda p: p.age < 12,
        "Adolescents (12-18 ans)": lambda p: (p.age >= 12) & (p.age < 18),
        "Adultes (>= 18 ans)": lambda p: p.age >= 18,
        "QI disponible": lambda p: p.fiq.notna(),
        "QI manquant": lambda p: p.fiq.isna(),
        "Mouvement faible (1er tiers)": lambda p: p.mean_fd <= low_fd,
        "Mouvement moyen (2e tiers)": lambda p: (p.mean_fd > low_fd) & (p.mean_fd <= high_fd),
        "Mouvement fort (3e tiers)": lambda p: p.mean_fd > high_fd,
    }
    rows = []
    for name, mask_fn in groups.items():
        for model, p in preds.items():
            sub = p[mask_fn(p)]
            if sub.y_true.nunique() < 2:
                continue
            low, high = bootstrap_auc(sub.y_true, sub.y_score)
            rows.append({"group": name, "model": model, "n": len(sub),
                         "n_asd": int(sub.y_true.sum()),
                         "auc": roc_auc_score(sub.y_true, sub.y_score),
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def motion_control(preds) -> pd.DataFrame:
    """Le score d'un modèle prédit-il le diagnostic au-delà du mouvement ?

    Régression logistique y ~ logit(score) + mean_fd (standardisés), comparée à
    y ~ mean_fd par un test du rapport de vraisemblance (1 ddl). Les scores sont
    déjà hors-échantillon : ce test ne réajuste pas le modèle d'imagerie.
    """
    import statsmodels.api as sm
    from scipy.stats import chi2, spearmanr

    rows = []
    for model, p in preds.items():
        if model == "motion":
            continue
        score = np.clip(p.y_score.to_numpy(), 1e-6, 1 - 1e-6)
        logit = np.log(score / (1 - score))
        fd = p.mean_fd.to_numpy()
        z = lambda v: (v - v.mean()) / v.std()
        y = p.y_true.to_numpy()
        full = sm.Logit(y, sm.add_constant(np.column_stack([z(logit), z(fd)]))).fit(disp=0)
        reduced = sm.Logit(y, sm.add_constant(z(fd))).fit(disp=0)
        lr = 2 * (full.llf - reduced.llf)
        rho_asd = spearmanr(p.y_score[p.y_true == 1], p.mean_fd[p.y_true == 1])[0]
        rho_ctl = spearmanr(p.y_score[p.y_true == 0], p.mean_fd[p.y_true == 0])[0]
        rows.append({"model": model, "coef_score": full.params[1], "coef_fd": full.params[2],
                     "p_fd_in_full": full.pvalues[2], "lr_stat": lr, "p_lr": chi2.sf(lr, 1),
                     "spearman_score_fd_asd": rho_asd, "spearman_score_fd_control": rho_ctl})
    return pd.DataFrame(rows)


def site_table(preds) -> pd.DataFrame:
    rows = []
    for model, p in preds.items():
        for site, sub in p.groupby("site"):
            low, high = bootstrap_auc(sub.y_true, sub.y_score, n=1000)
            rows.append({"model": model, "site": site, "n": len(sub),
                         "auc": roc_auc_score(sub.y_true, sub.y_score),
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_roc(preds, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for model, p in preds.items():
        fpr, tpr, _ = roc_curve(p.y_true, p.y_score)
        auc = roc_auc_score(p.y_true, p.y_score)
        ax.plot(fpr, tpr, color=COLORS[model], lw=1.6, label=f"{MODELS[model]['label']} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set_xlabel("1 - spécificité")
    ax.set_ylabel("Sensibilité")
    ax.set_title("Courbes ROC, validation imbriquée (856 sujets)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_calibration(preds, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for model, p in preds.items():
        frac, mean = calibration_curve(p.y_true, p.y_score, n_bins=8, strategy="quantile")
        brier = brier_score_loss(p.y_true, p.y_score)
        ax.plot(mean, frac, marker="o", ms=3, color=COLORS[model],
                label=f"{MODELS[model]['label']} (Brier {brier:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set_xlabel("Probabilité prédite de TSA")
    ax.set_ylabel("Proportion observée de TSA")
    ax.set_title("Calibration (déciles de prédiction)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_forest(sites, preds, models, path):
    plt = _plt()
    order = sorted(sites.site.unique())
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    offsets = np.linspace(-0.25, 0.25, len(models))
    for off, model in zip(offsets, models):
        sub = sites[sites.model == model].set_index("site").loc[order]
        ypos = np.arange(len(order)) + off
        ax.errorbar(sub.auc, ypos, xerr=[sub.auc - sub.ci_low, sub.ci_high - sub.auc],
                    fmt="o", ms=3, lw=0.8, color=COLORS[model], label=MODELS[model]["label"])
    for model in models:
        pooled = roc_auc_score(preds[model].y_true, preds[model].y_score)
        ax.axvline(pooled, color=COLORS[model], lw=0.8, ls="--")
    ax.axvline(0.5, color="black", lw=0.8, ls=":")
    n = sites[sites.model == models[0]].set_index("site").loc[order, "n"]
    ax.set_yticks(np.arange(len(order)), [f"{s} (n={k})" for s, k in zip(order, n)])
    ax.invert_yaxis()
    ax.set_xlabel("AUC du site tenu à l'écart (IC bootstrap 95 %)")
    ax.set_title("AUC par site ; tirets = AUC poolée")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_subgroups(groups, models, path):
    plt = _plt()
    names = list(dict.fromkeys(groups.group))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.8 / len(models)
    for k, model in enumerate(models):
        sub = groups[groups.model == model].set_index("group").reindex(names)
        x = np.arange(len(names)) + (k - (len(models) - 1) / 2) * width
        ax.bar(x, sub.auc - 0.5, width, bottom=0.5, color=COLORS[model], label=MODELS[model]["label"])
        ax.errorbar(x, sub.auc, yerr=[sub.auc - sub.ci_low, sub.ci_high - sub.auc],
                    fmt="none", ecolor="black", lw=0.6)
    ax.axhline(0.5, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel("AUC (IC 95 %)")
    ax.set_ylim(0.35, 0.95)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_nested_vs_reported(models_tab, path):
    plt = _plt()
    reported = REPORTED_AUC
    sub = models_tab[models_tab.model.isin(reported)]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    y = np.arange(len(sub))
    ax.scatter([reported[m] for m in sub.model], y, marker="x", color="black", label="Rapporté par le rôle")
    ax.errorbar(sub.auc, y, xerr=[sub.auc - sub.ci_low, sub.ci_high - sub.auc], fmt="o",
                color="#c0392b", ms=4, lw=1, label="Imbriqué (rôle 5)")
    ax.set_yticks(y, sub.label)
    ax.invert_yaxis()
    ax.axvline(0.5, color="black", lw=0.8, ls=":")
    ax.set_xlabel("AUC poolée leave-site-out")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Chiffres rapportés par les rôles 1 à 4 (README, rapports et JSON de leurs branches).
REPORTED_AUC = {"m0": 0.616, "smri": 0.606, "smri_combat": 0.649, "m1": 0.735,
                "m2": 0.633, "m4": 0.738}


# ---------------------------------------------------------------- LaTeX
def _f(x, d=3):
    return f"{x:.{d}f}"


def _p(p):
    return "$<$0.001" if p < 0.001 else _f(p, 3)


def write_tables(models_tab, comp, groups):
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in models_tab.itertuples():
        rep = REPORTED_AUC.get(r.model)
        lines.append(
            f"{r.label} & {r.n_features} & {_f(rep) if rep else '--'} & \\textbf{{{_f(r.auc)}}} "
            f"& [{_f(r.ci_low)}, {_f(r.ci_high)}] & {_f(r.median_site_auc)} "
            f"& {_f(r.sensitivity_inner)} & {_f(r.specificity_inner)} & {_f(r.brier)} \\\\"
        )
    (TABLES / "modeles.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for r in comp.itertuples():
        lines.append(
            f"{MODELS[r.a]['label']} vs {MODELS[r.b]['label']} & {_f(r.delta, 3)} "
            f"& [{_f(r.boot_low)}, {_f(r.boot_high)}] & {_f(r.z, 2)} & {_p(r.p_delong)} "
            f"& {_p(r.p_holm)} \\\\"
        )
    (TABLES / "comparaisons.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for name in dict.fromkeys(groups.group):
        sub = groups[groups.group == name].set_index("model")
        n = int(sub.n.iloc[0])
        cells = [
            f"{_f(sub.loc[m, 'auc'])} [{_f(sub.loc[m, 'ci_low'], 2)}, {_f(sub.loc[m, 'ci_high'], 2)}]"
            if m in sub.index else "--"
            for m in ("m0", "m1", "m4")
        ]
        lines.append(f"{name} & {n} & " + " & ".join(cells) + " \\\\")
    (TABLES / "sous_groupes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


MACRO = {"m0": "Mzero", "smri": "Smri", "smri_combat": "SmriCombat", "m1": "Mone",
         "m2": "Mtwo", "m4": "Mfour", "motion": "Motion"}


def write_macros(models_tab, comp) -> None:
    """Chiffres cités dans le texte du rapport : ``\\aucMone``, ``\\pholmMfourMone``…
    """
    lines = ["% Fichier généré par src/evaluation/compare_models.py : ne pas modifier."]
    for r in models_tab.itertuples():
        k = MACRO[r.model]
        lines += [
            f"\\newcommand{{\\auc{k}}}{{{_f(r.auc)}}}",
            f"\\newcommand{{\\ci{k}}}{{[{_f(r.ci_low)}\\,; {_f(r.ci_high)}]}}",
            f"\\newcommand{{\\medsite{k}}}{{{_f(r.median_site_auc)}}}",
            f"\\newcommand{{\\sens{k}}}{{{_f(r.sensitivity_inner)}}}",
            f"\\newcommand{{\\spec{k}}}{{{_f(r.specificity_inner)}}}",
            f"\\newcommand{{\\bacc{k}}}{{{_f(r.balanced_accuracy_inner)}}}",
            f"\\newcommand{{\\brier{k}}}{{{_f(r.brier)}}}",
            f"\\newcommand{{\\chosen{k}}}{{{_tex_text(r.most_chosen)}}}",
            f"\\newcommand{{\\nchosen{k}}}{{{r.chosen_counts[r.most_chosen]}}}",
            f"\\newcommand{{\\reported{k}}}{{{_f(REPORTED_AUC[r.model]) if r.model in REPORTED_AUC else '--'}}}",
        ]
    for r in comp.itertuples():
        lines.append(
            f"{MODELS[r.a]['label']} vs {MODELS[r.b]['label']} & {_f(r.delta, 3)} "
            f"& [{_f(r.boot_low)}, {_f(r.boot_high)}] & {_f(r.z, 2)} & {_p(r.p_delong)} "
            f"& {_p(r.p_holm)} \\\\"
        )
    (TABLES / "comparaisons.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for name in dict.fromkeys(groups.group):
        sub = groups[groups.group == name].set_index("model")
        n = int(sub.n.iloc[0])
        cells = [
            f"{_f(sub.loc[m, 'auc'])} [{_f(sub.loc[m, 'ci_low'], 2)}, {_f(sub.loc[m, 'ci_high'], 2)}]"
            if m in sub.index else "--"
            for m in ("m0", "m1", "m4")
        ]
        lines.append(f"{name} & {n} & " + " & ".join(cells) + " \\\\")
    (TABLES / "sous_groupes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


MACRO = {"m0": "Mzero", "smri": "Smri", "smri_combat": "SmriCombat", "m1": "Mone",
         "m2": "Mtwo", "m4": "Mfour", "motion": "Motion"}


def write_macros(models_tab, comp) -> None:
    """Chiffres cités dans le texte du rapport : ``\\aucMone``, ``\\pholmMfourMone``…
    """
    lines = ["% Fichier généré par src/evaluation/compare_models.py : ne pas modifier."]
    for r in models_tab.itertuples():
        k = MACRO[r.model]
        lines += [
            f"\\newcommand{{\\auc{k}}}{{{_f(r.auc)}}}",
            f"\\newcommand{{\\ci{k}}}{{[{_f(r.ci_low)}\\,; {_f(r.ci_high)}]}}",
            f"\\newcommand{{\\medsite{k}}}{{{_f(r.median_site_auc)}}}",
            f"\\newcommand{{\\sens{k}}}{{{_f(r.sensitivity_inner)}}}",
            f"\\newcommand{{\\spec{k}}}{{{_f(r.specificity_inner)}}}",
            f"\\newcommand{{\\bacc{k}}}{{{_f(r.balanced_accuracy_inner)}}}",
            f"\\newcommand{{\\brier{k}}}{{{_f(r.brier)}}}",
            f"\\newcommand{{\\chosen{k}}}{{{_tex_text(r.most_chosen)}}}",
            f"\\newcommand{{\\nchosen{k}}}{{{r.chosen_counts[r.most_chosen]}}}",
            f"\\newcommand{{\\reported{k}}}{{{_f(REPORTED_AUC[r.model]) if r.model in REPORTED_AUC else '--'}}}",
        ]
        perm = RESULTS / f"permutation_{r.model}.json"
        if perm.is_file():
            info = json.loads(perm.read_text("utf-8"))
            sign = "\\leq" if info["p_is_bound"] else "="
            lines += [
                f"\\newcommand{{\\perm{k}}}{{$p {sign} {info['p_value']:.4f}$}}",
                f"\\newcommand{{\\permnull{k}}}{{{_f(info['null_mean'])}}}",
                f"\\newcommand{{\\permn{k}}}{{{info['n_permutations']}}}",
                f"\\newcommand{{\\permobs{k}}}{{{_f(info['observed_auc'])}}}",
            ]
        else:
            lines += [
                f"\\newcommand{{\\perm{k}}}{{\\todo{{p {r.model} (Colab)}}}}",
                f"\\newcommand{{\\permnull{k}}}{{\\todo{{moyenne nulle {r.model}}}}}",
                f"\\newcommand{{\\permn{k}}}{{\\todo{{1000}}}}",
                f"\\newcommand{{\\permobs{k}}}{{\\todo{{AUC}}}}",
            ]
    for r in comp.itertuples():
        k = MACRO[r.a] + MACRO[r.b]
        lines += [
            f"\\newcommand{{\\delta{k}}}{{{r.delta:+.3f}}}",
            f"\\newcommand{{\\boot{k}}}{{[{r.boot_low:+.3f}\\,; {r.boot_high:+.3f}]}}",
            f"\\newcommand{{\\pdelong{k}}}{{{_p(r.p_delong)}}}",
            f"\\newcommand{{\\pholm{k}}}{{{_p(r.p_holm)}}}",
        ]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "chiffres.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _tex_text(text: str) -> str:
    return str(text).replace("_", "\\_").replace("%", "\\%")


def _write_motion_table(motion: pd.DataFrame) -> None:
    lines = []
    for r in motion.itertuples():
        lines.append(
            f"{MODELS[r.model]['label']} & {_f(r.coef_score, 2)} & {_f(r.coef_fd, 2)} "
            f"& {_f(r.lr_stat, 1)} & {_p(r.p_lr)} & {_f(r.spearman_score_fd_asd, 2)} "
            f"& {_f(r.spearman_score_fd_control, 2)} \\\\"
        )
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "mouvement.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    preds = load_predictions()
    FIGURES.mkdir(parents=True, exist_ok=True)
    models_tab = model_table(preds)
    comp = comparison_table(preds)
    groups = subgroup_table(preds)
    sites = site_table(preds)
    models_tab.drop(columns="chosen_counts").to_csv(RESULTS / "compare_models.csv", index=False)
    comp.to_csv(RESULTS / "compare_pairs.csv", index=False)
    groups.to_csv(RESULTS / "compare_subgroups.csv", index=False)
    sites.to_csv(RESULTS / "compare_sites.csv", index=False)
    motion = motion_control(preds) if "motion" in preds else pd.DataFrame()
    motion.to_csv(RESULTS / "compare_motion_control.csv", index=False)
    if len(motion):
        _write_motion_table(motion)

    plot_roc(preds, FIGURES / "roc_modeles.png")
    plot_calibration(preds, FIGURES / "calibration.png")
    main_models = [m for m in ("m0", "m1", "m4") if m in preds]
    plot_forest(sites, preds, main_models, FIGURES / "forest_sites.png")
    plot_subgroups(groups, main_models, FIGURES / "sous_groupes.png")
    plot_nested_vs_reported(models_tab, FIGURES / "rapporte_vs_imbrique.png")
    write_tables(models_tab, comp, groups)
    write_macros(models_tab, comp)

    pd.set_option("display.width", 200)
    print(models_tab[["model", "auc", "ci_low", "ci_high", "median_site_auc",
                      "balanced_accuracy_inner", "brier", "most_chosen"]].round(3))
    print(comp.round(4))


if __name__ == "__main__":
    main()
