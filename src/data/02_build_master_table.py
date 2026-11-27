"""Construit le tableau maître, le journal d'exclusions et les plis.

Lit data/raw/abide_phenotype_raw.csv et data/raw/abide_cc200_timeseries.pkl.
N'écrit jamais ADOS, ADI-R ou SRS : ces scores ont servi au diagnostic.

Recodages (codes ABIDE -> colonnes du projet) :
- DX_GROUP 1 (TSA) -> label 1, DX_GROUP 2 (contrôle) -> label 0
- SEX 1 (homme) -> sex 0, SEX 2 (femme) -> sex 1
- FIQ -9999 -> valeur manquante (le sujet reste dans l'étude)
- HANDEDNESS_CATEGORY -> handedness, -9999 -> valeur manquante
- func_mean_fd -> mean_fd, en millimètres

Les critères sont appliqués dans l'ordre. Un sujet n'a qu'une seule raison,
la première qui s'applique. Le filtre « site trop petit ou une seule classe »
est calculé après les autres, sur les sujets encore là.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Seuil de mouvement, en mm. Ne pas le modifier sans accord du groupe.
MAX_FD = 0.2
MIN_VOLUMES = 100
MIN_SITE_N = 20

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PHENO_CSV = RAW / "abide_phenotype_raw.csv"
SERIES_PKL = RAW / "abide_cc200_timeseries.pkl"

MASTER_CSV = PROCESSED / "master_table.csv"
EXCLUSIONS_CSV = PROCESSED / "exclusions_log.csv"
FOLDS_CSV = PROCESSED / "folds.csv"
REPORT_TXT = PROCESSED / "data_report.txt"

MASTER_COLUMNS = [
    "subject_id",
    "site",
    "label",
    "age",
    "sex",
    "fiq",
    "handedness",
    "mean_fd",
]
# Ces motifs ne doivent apparaître dans aucune colonne écrite.
FORBIDDEN_COLUMNS = ("ados", "adi", "srs")

REASON_ORDER = [
    "no_filename",
    "missing_timeseries",
    "too_few_volumes",
    "missing_site",
    "missing_age",
    "missing_sex",
    "missing_mean_fd",
    "mean_fd_above_max",
    "site_fewer_than_20",
    "site_single_class",
]


def _as_missing_number(values: pd.Series) -> pd.Series:
    """NaN et le code ABIDE -9999 deviennent des valeurs manquantes."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.mask(numeric.eq(-9999))


def _clean_handedness(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text in {"", "-9999", "nan", "NaN", "None"}:
        return pd.NA
    return text


def _n_volumes(array: np.ndarray) -> int:
    """Nombre de volumes. Les fichiers CC200 sont (temps, 200 régions)."""
    return int(np.asarray(array).shape[0])


def _prepare(pheno: pd.DataFrame, volumes: dict[str, int]) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "sub_id": pheno["SUB_ID"].astype(int),
            "subject_id": pheno["FILE_ID"].astype(str).str.strip(),
            "site": pheno["SITE_ID"].astype(str).str.strip(),
            "dx_group": pd.to_numeric(pheno["DX_GROUP"], errors="coerce"),
            "age": _as_missing_number(pheno["AGE_AT_SCAN"]),
            "sex_raw": pd.to_numeric(pheno["SEX"], errors="coerce"),
            "fiq": _as_missing_number(pheno["FIQ"]),
            "handedness": pheno["HANDEDNESS_CATEGORY"].map(_clean_handedness),
            "mean_fd": _as_missing_number(pheno["func_mean_fd"]),
        }
    )
    unknown_dx = set(table["dx_group"].dropna().unique()) - {1, 2}
    if unknown_dx:
        raise ValueError(f"DX_GROUP inattendu, je m'arrête : {sorted(unknown_dx)}")
    table["label"] = table["dx_group"].map({1: 1, 2: 0})
    # ABIDE : 1 = homme, 2 = femme. Ici 1 = femme.
    table["sex"] = table["sex_raw"].map({1: 0, 2: 1})
    table["n_volumes"] = table["subject_id"].map(volumes)
    table.loc[table["subject_id"].eq("no_filename"), "n_volumes"] = np.nan
    return table


def _individual_reason(row: pd.Series) -> str | None:
    file_id = row["subject_id"]
    if file_id == "no_filename" or file_id == "":
        return "no_filename"
    if pd.isna(row["n_volumes"]):
        return "missing_timeseries"
    if int(row["n_volumes"]) < MIN_VOLUMES:
        return "too_few_volumes"
    if pd.isna(row["site"]) or row["site"] in {"", "nan"}:
        return "missing_site"
    if pd.isna(row["age"]):
        return "missing_age"
    if pd.isna(row["sex"]):
        return "missing_sex"
    if pd.isna(row["mean_fd"]):
        return "missing_mean_fd"
    if float(row["mean_fd"]) > MAX_FD:
        return "mean_fd_above_max"
    return None


def _exclude(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reasons = table.apply(_individual_reason, axis=1)
    remaining = table.loc[reasons.isna()].copy()

    site_reason: dict[str, str] = {}
    for site, group in remaining.groupby("site", sort=True):
        n_classes = int(group["label"].nunique(dropna=True))
        if len(group) < MIN_SITE_N:
            site_reason[str(site)] = "site_fewer_than_20"
        elif n_classes < 2:
            site_reason[str(site)] = "site_single_class"
    if site_reason:
        site_mask = remaining["site"].isin(site_reason)
        reasons.loc[remaining.index[site_mask]] = remaining.loc[
            site_mask, "site"
        ].map(site_reason)

    excluded = table.loc[reasons.notna()].copy()
    excluded["reason"] = reasons.loc[excluded.index].astype(str)
    kept = table.loc[reasons.isna()].copy()
    return kept, excluded


def _master(kept: pd.DataFrame) -> pd.DataFrame:
    master = kept.loc[:, MASTER_COLUMNS].copy()
    master["label"] = master["label"].astype(int)
    master["sex"] = master["sex"].astype(int)
    master = master.sort_values(["site", "subject_id"], kind="mergesort")
    master = master.reset_index(drop=True)
    return master


def _exclusions(excluded: pd.DataFrame) -> pd.DataFrame:
    log = excluded.loc[:, ["subject_id", "sub_id", "site", "reason"]].copy()
    log["sub_id"] = log["sub_id"].astype(int)
    log["reason"] = pd.Categorical(
        log["reason"], categories=REASON_ORDER, ordered=True
    )
    log = log.sort_values(["reason", "site", "sub_id"], kind="mergesort")
    log = log.reset_index(drop=True)
    log["reason"] = log["reason"].astype(str)
    return log


def _folds(master: pd.DataFrame) -> pd.DataFrame:
    sites = sorted(master["site"].unique())
    fold_of = {site: index for index, site in enumerate(sites)}
    folds = master.loc[:, ["subject_id", "site"]].copy()
    folds["fold"] = folds["site"].map(fold_of).astype(int)
    return folds.reset_index(drop=True)


def _check(pheno_n: int, master: pd.DataFrame, log: pd.DataFrame, folds: pd.DataFrame) -> None:
    if list(master.columns) != MASTER_COLUMNS:
        raise RuntimeError(f"Colonnes inattendues : {list(master.columns)}")
    lowered = " ".join(master.columns).lower()
    for forbidden in FORBIDDEN_COLUMNS:
        if forbidden in lowered:
            raise RuntimeError(f"Colonne interdite écrite dans master_table : {forbidden}")
    if master["label"].isna().any() or master["sex"].isna().any():
        raise RuntimeError("label ou sex manquant chez un sujet conservé")
    if master["subject_id"].duplicated().any():
        raise RuntimeError("subject_id en double dans master_table")
    if log["sub_id"].duplicated().any():
        raise RuntimeError("un sujet a deux raisons d'exclusion")
    if len(master) + len(log) != pheno_n:
        raise RuntimeError(
            f"Conservés ({len(master)}) + exclus ({len(log)}) != {pheno_n}"
        )
    if set(master["subject_id"]) != set(folds["subject_id"]):
        raise RuntimeError("folds.csv ne contient pas exactement les sujets conservés")
    if master["subject_id"].isin(log["subject_id"]).any() and log["subject_id"].ne(
        "no_filename"
    ).any():
        overlap = set(master["subject_id"]) & set(log["subject_id"]) - {"no_filename"}
        if overlap:
            raise RuntimeError(f"Sujets à la fois conservés et exclus : {sorted(overlap)[:5]}")


def _report(
    pheno_n: int,
    n_series: int,
    master: pd.DataFrame,
    log: pd.DataFrame,
    folds: pd.DataFrame,
) -> str:
    n_kept = len(master)
    n_excluded = len(log)
    percent = 100.0 * n_excluded / pheno_n if pheno_n else 0.0
    lines = [
        "Rapport de données ABIDE I",
        "Validation prévue : leave-site-out (un site = un pli).",
        f"Seuil de mouvement MAX_FD = {MAX_FD:.1f} mm (strictement supérieur exclu).",
        f"Séries de moins de {MIN_VOLUMES} volumes exclues.",
        f"Site exclu s'il reste moins de {MIN_SITE_N} sujets ou une seule classe.",
        "",
        f"Téléchargés (lignes du phénotype) : {pheno_n}",
        f"Séries temporelles téléchargées    : {n_series}",
        f"Conservés                          : {n_kept}",
        f"Exclus                             : {n_excluded} ({percent:.1f} %)",
        "",
        "Exclusions par raison",
    ]
    counts = log["reason"].value_counts()
    for reason in REASON_ORDER:
        n_reason = int(counts.get(reason, 0))
        if n_reason:
            lines.append(f"  {reason:<22} {n_reason:4d}")
    if n_excluded == 0:
        lines.append("  (aucune)")

    lines.extend(
        [
            "",
            "Effectifs par site (sujets conservés)",
            f"  {'site':<12} {'n':>5} {'TSA':>5} {'contrôle':>9} {'% femmes':>9} {'FIQ manquant':>13}",
        ]
    )
    missing_fiq = int(master["fiq"].isna().sum())
    for site, group in master.groupby("site", sort=True):
        n_site = len(group)
        n_asd = int((group["label"] == 1).sum())
        n_control = int((group["label"] == 0).sum())
        pct_female = 100.0 * (group["sex"] == 1).sum() / n_site
        n_fiq = int(group["fiq"].isna().sum())
        lines.append(
            f"  {site:<12} {n_site:5d} {n_asd:5d} {n_control:9d} "
            f"{pct_female:8.1f}% {n_fiq:13d}"
        )
    lines.extend(["", "Sites entièrement exclus"])
    kept_sites = set(master["site"])
    dropped = False
    for site, group in log.groupby("site", sort=True):
        if site in kept_sites:
            continue
        dropped = True
        parts = [
            f"{reason} {int(n)}"
            for reason, n in group["reason"].value_counts().items()
        ]
        lines.append(f"  {site:<12} n={len(group):3d}  " + ", ".join(parts))
    if not dropped:
        lines.append("  (aucun)")
    lines.extend(
        [
            "",
            f"FIQ manquant parmi les conservés : {missing_fiq}",
            "  (le code -9999 a été mis à manquant ; ce n'est pas un motif d'exclusion)",
            "",
            "Plis (numérotés à partir de 0, sites triés par nom)",
        ]
    )
    for site, fold in (
        folds.loc[:, ["site", "fold"]].drop_duplicates().sort_values("fold").itertuples(index=False)
    ):
        lines.append(f"  pli {int(fold):2d}  {site}")
    lines.extend(
        [
            "",
            "Note : 77 sujets du phénotype ont FILE_ID = no_filename.",
            "Ce texte n'est pas un identifiant unique. exclusions_log.csv",
            "ajoute la colonne sub_id (SUB_ID ABIDE, unique) pour les retrouver.",
            "Handedness vient de HANDEDNESS_CATEGORY (R, L, Ambi, Mixed, L->R).",
            "HANDEDNESS_SCORES n'est pas utilisé : il manque pour la majorité des sujets.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    pheno = pd.read_csv(PHENO_CSV)
    with SERIES_PKL.open("rb") as handle:
        series = pickle.load(handle)
    volumes = {str(file_id).strip(): _n_volumes(values) for file_id, values in series.items()}

    prepared = _prepare(pheno, volumes)
    kept, excluded = _exclude(prepared)
    master = _master(kept)
    log = _exclusions(excluded)
    folds = _folds(master)
    _check(len(pheno), master, log, folds)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    master.to_csv(MASTER_CSV, index=False)
    log.to_csv(EXCLUSIONS_CSV, index=False)
    folds.to_csv(FOLDS_CSV, index=False)
    report = _report(len(pheno), len(series), master, log, folds)
    REPORT_TXT.write_text(report, encoding="utf-8", newline="\n")

    excluded_share = len(log) / len(pheno)
    print(report)
    if excluded_share > 0.5:
        print(
            "ATTENTION : plus de la moitié des sujets sont exclus avec "
            f"MAX_FD = {MAX_FD:.1f} mm. Le seuil n'a pas été changé. "
            "Un seuil souvent utilisé dans la littérature ABIDE est 0.5 mm. "
            "Dis-moi si tu veux que je relance avec un autre MAX_FD."
        )


if __name__ == "__main__":
    main()
