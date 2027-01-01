"""Quelles connexions CC200 portent la prédiction du modèle fMRI ? (rôle 5)

Entrée : les coefficients des 18 modèles externes de la validation imbriquée
(``results/role5/nested_m1_interpretation.npz``). Les variables étant
standardisées dans le pli, un coefficient = effet d'un écart-type de connectivité
sur le log-odds de TSA. Coefficient > 0 : connexion plus forte chez les TSA
(à âge, sexe, QI non contrôlés).

On ne garde pas une connexion parce qu'elle a un gros coefficient une fois :
on regarde sa stabilité sur les 18 plis (signe constant, présence dans le top 1 %).

Atlas : ``atlas/CC200_ROI_labels.csv`` (Preprocessed Connectomes Project,
ressource ABIDE publique). Hypothèse : la colonne k des séries ``rois_cc200``
correspond à la ROI numéro k+1 (ordre croissant des étiquettes, convention PCP).

Usage :
    python src/interpretation/fmri_connectivity.py [--model m1]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results" / "role5"
FIGURES = ROOT / "rapport" / "figures"
TABLES = ROOT / "rapport" / "tables"
ATLAS = Path(__file__).resolve().parent / "atlas" / "CC200_ROI_labels.csv"
N_ROIS = 200
TOP_FRACTION = 0.01


def load_atlas() -> pd.DataFrame:
    raw = pd.read_csv(ATLAS, skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    rows = []
    for r in raw.itertuples(index=False):
        coords = [float(v) for v in re.findall(r"-?\d+\.?\d*", str(r[2]))]
        aal = re.findall(r'"([^"]+)":\s*([\d.]+)', str(r[4]))
        aal = [a for a in aal if a[0] != "None"]
        rows.append({
            "roi": int(r[0]),
            "x": coords[0], "y": coords[1], "z": coords[2],
            "aal": aal[0][0] if aal else "non étiquetée",
        })
    atlas = pd.DataFrame(rows).sort_values("roi").reset_index(drop=True)
    if len(atlas) != N_ROIS or atlas.roi.tolist() != list(range(1, N_ROIS + 1)):
        raise RuntimeError("Atlas CC200 inattendu.")
    atlas["network"] = atlas.aal.map(_lobe)
    return atlas


def _lobe(aal: str) -> str:
    rules = [
        ("Frontal|Precentral|Supp_Motor|Olfactory|Rectus|Paracentral", "frontal"),
        ("Temporal|Heschl|Fusiform", "temporal"),
        ("Parietal|Postcentral|Angular|SupraMarginal|Precuneus", "pariétal"),
        ("Occipital|Calcarine|Cuneus|Lingual", "occipital"),
        ("Cingul", "cingulaire"),
        ("Insula", "insula"),
        ("Caudate|Putamen|Pallidum|Thalamus|Amygdala|Hippocampus", "sous-cortical"),
        ("Cerebelum|Vermis", "cervelet"),
    ]
    for pattern, name in rules:
        if re.search(pattern, aal):
            return name
    return "autre"


def connection_table(coef: np.ndarray, names: np.ndarray, atlas: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par connexion : moyenne, écart-type, constance du signe, top 1 %."""
    fc = np.array([n.startswith("fc_") for n in names])
    coef = coef[:, fc]
    index = np.array([int(n[3:]) for n in names[fc]])
    tri_i, tri_j = np.triu_indices(N_ROIS, k=1)
    mean = np.nanmean(coef, axis=0)
    sd = np.nanstd(coef, axis=0, ddof=1)
    sign = np.sign(mean)
    same_sign = np.nanmean(np.sign(coef) == sign, axis=0)
    k = max(1, int(TOP_FRACTION * coef.shape[1]))
    top_rank = np.argsort(-np.abs(coef), axis=1)[:, :k]
    in_top = np.zeros(coef.shape[1])
    for row in top_rank:
        in_top[row] += 1
    table = pd.DataFrame({
        "feature": names[fc],
        "roi_a": tri_i[index] + 1,
        "roi_b": tri_j[index] + 1,
        "mean_coef": mean,
        "sd_coef": sd,
        "same_sign": same_sign,
        "top1pct_freq": in_top / coef.shape[0],
    })
    lab = atlas.set_index("roi")
    table["aal_a"] = table.roi_a.map(lab.aal)
    table["aal_b"] = table.roi_b.map(lab.aal)
    table["lobe_a"] = table.roi_a.map(lab.network)
    table["lobe_b"] = table.roi_b.map(lab.network)
    return table.sort_values("mean_coef", key=np.abs, ascending=False).reset_index(drop=True)


def roi_table(conn: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    weight = pd.concat([
        conn[["roi_a", "mean_coef"]].rename(columns={"roi_a": "roi"}),
        conn[["roi_b", "mean_coef"]].rename(columns={"roi_b": "roi"}),
    ])
    weight["abs"] = weight.mean_coef.abs()
    out = weight.groupby("roi").agg(sum_abs=("abs", "sum"), net=("mean_coef", "sum"))
    out = out.join(atlas.set_index("roi"))
    return out.sort_values("sum_abs", ascending=False).reset_index()


def lobe_matrix(conn: pd.DataFrame) -> pd.DataFrame:
    """Somme des |coefficients| entre paires de lobes, divisée par le nombre de connexions."""
    frame = conn.assign(abs=conn.mean_coef.abs())
    pair = frame.apply(lambda r: tuple(sorted((r.lobe_a, r.lobe_b))), axis=1)
    agg = frame.groupby(pair)["abs"].mean()
    lobes = sorted(set(frame.lobe_a) | set(frame.lobe_b))
    mat = pd.DataFrame(np.nan, index=lobes, columns=lobes)
    for (a, b), v in agg.items():
        mat.loc[a, b] = mat.loc[b, a] = v
    return mat


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_matrix(conn: pd.DataFrame, path: Path, title: str) -> None:
    plt = _plt()
    mat = np.zeros((N_ROIS, N_ROIS))
    mat[conn.roi_a - 1, conn.roi_b - 1] = conn.mean_coef
    mat = mat + mat.T
    lim = np.quantile(np.abs(conn.mean_coef), 0.999)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xlabel("ROI CC200")
    ax.set_ylabel("ROI CC200")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("coefficient moyen (rouge : plus fort chez TSA)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_top_connections(conn: pd.DataFrame, path: Path, n: int = 20) -> None:
    plt = _plt()
    top = conn.head(n).iloc[::-1]
    labels = [f"{a} ({ra}) – {b} ({rb})" for a, ra, b, rb in
              zip(top.aal_a, top.roi_a, top.aal_b, top.roi_b)]
    colors = np.where(top.mean_coef > 0, "#c0392b", "#2c7bb6")
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.barh(range(n), top.mean_coef, xerr=top.sd_coef, color=colors, ecolor="#555", error_kw={"lw": 0.6})
    for y, (c, s, f) in enumerate(zip(top.mean_coef, top.sd_coef, top.top1pct_freq)):
        ax.text(c + np.sign(c) * s, y, f"  {f:.0%}" if c > 0 else f"{f:.0%}  ", va="center",
                ha="left" if c > 0 else "right", fontsize=6)
    ax.set_yticks(range(n), labels, fontsize=6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("coefficient moyen sur 18 plis (± écart-type)\n% : part des plis où la connexion est dans le top 1 %")
    ax.set_title("20 connexions les plus influentes\nrouge : plus forte chez TSA ; bleu : plus faible")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_lobes(mat: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(mat.to_numpy() * 1e4, cmap="viridis")
    ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(mat)), mat.index)
    for i in range(len(mat)):
        for j in range(len(mat)):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v * 1e4:.1f}", ha="center", va="center", fontsize=6, color="white")
    ax.set_title("|coefficient| moyen par paire de lobes (×1e-4)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_latex(conn: pd.DataFrame, rois: pd.DataFrame, n: int = 10) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in conn.head(n).itertuples():
        lines.append(
            f"{r.roi_a} -- {r.roi_b} & {_tex(r.aal_a)} & {_tex(r.aal_b)} & "
            f"{r.mean_coef * 1e3:+.2f} & {r.same_sign:.0%} & {r.top1pct_freq:.0%} \\\\"
        )
    (TABLES / "fmri_connexions.tex").write_text("\n".join(lines).replace("%", "\\%") + "\n", encoding="utf-8")
    lines = []
    for r in rois.head(n).itertuples():
        lines.append(
            f"{r.roi} & {_tex(r.aal)} & {r.network} & ({r.x:.0f}, {r.y:.0f}, {r.z:.0f}) & "
            f"{r.sum_abs * 1e3:.1f} \\\\"
        )
    (TABLES / "fmri_rois.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _tex(text: str) -> str:
    return str(text).replace("_", "\\_")


def modality_share(model: str = "m4") -> pd.DataFrame | None:
    """Part du |coefficient| total par modalité dans le modèle fusionné."""
    path = RESULTS / f"nested_{model}_interpretation.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    names = data["feature_names"].astype(str)
    coef = np.abs(np.nanmean(data["coef"], axis=0))
    groups = np.where(np.char.startswith(names, "fc_"), "fMRI",
                      np.where(np.isin(names, ["age", "sex", "fiq"]), "phénotype", "sMRI"))
    frame = pd.DataFrame({"group": groups, "abs": coef})
    out = frame.groupby("group").agg(n=("abs", "size"), total=("abs", "sum"), mean=("abs", "mean"))
    out["share"] = out.total / out.total.sum()
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    args = parser.parse_args()
    data = np.load(RESULTS / f"nested_{args.model}_interpretation.npz")
    if "coef" not in data:
        raise RuntimeError("Pas de coefficients : le modèle choisi n'est pas linéaire.")
    names = data["feature_names"].astype(str)
    atlas = load_atlas()
    conn = connection_table(data["coef"], names, atlas)
    rois = roi_table(conn, atlas)
    lobes = lobe_matrix(conn)
    FIGURES.mkdir(parents=True, exist_ok=True)
    conn.head(500).to_csv(RESULTS / f"fmri_{args.model}_top_connections.csv", index=False)
    rois.to_csv(RESULTS / f"fmri_{args.model}_roi_importance.csv", index=False)
    lobes.to_csv(RESULTS / f"fmri_{args.model}_lobes.csv")
    plot_matrix(conn, FIGURES / "fmri_matrice_coefficients.png",
                "Coefficients moyens M1 (18 plis externes)")
    plot_top_connections(conn, FIGURES / "fmri_top_connexions.png")
    plot_lobes(lobes, FIGURES / "fmri_lobes.png")
    write_latex(conn, rois)
    stable = conn[(conn.same_sign == 1.0) & (conn.top1pct_freq >= 0.5)]
    print(f"Connexions au signe constant sur 18 plis et dans le top 1 % au moins 1 fois sur 2 : {len(stable)}")
    print(f"Part positive (TSA > témoin) parmi le top 100 : {(conn.head(100).mean_coef > 0).mean():.0%}")
    print(rois.head(10)[["roi", "aal", "network", "sum_abs"]])
    share = modality_share()
    if share is not None:
        share.to_csv(RESULTS / "m4_modality_share.csv", index=False)
        print(share)


if __name__ == "__main__":
    main()
