"""Télécharge ABIDE I : phénotype brut et séries temporelles CC200 (CPAC).

Paramètres fixés par le projet (ne pas les changer sans accord du groupe) :
pipeline cpac, atlas rois_cc200, filtre passe-bande, pas de régression
du signal global, pas de filtre qualité.

Le CSV brut garde aussi les sujets ``no_filename``. Nilearn les retire
avant de télécharger les séries : c'est attendu (pas de fichier
prétraité dans la release PCP). Un site est signalé comme incomplet
seulement si le nombre de séries téléchargées est inférieur au nombre
de sujets qui ont un vrai FILE_ID dans ce CSV.
"""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

import pandas as pd
from nilearn.datasets import fetch_abide_pcp

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
NILEARN_DIR = RAW / "nilearn_data"
PHENO_CSV = RAW / "abide_phenotype_raw.csv"
SERIES_PKL = RAW / "abide_cc200_timeseries.pkl"
PHENO_NAME = "Phenotypic_V1_0b_preprocessed1.csv"

# Effectifs du fichier phénotypique officiel ABIDE I (N = 1112).
# with_file = sujets dont FILE_ID n'est pas "no_filename".
PUBLISHED = {
    "CALTECH": (38, 37),
    "CMU": (27, 27),
    "KKI": (55, 48),
    "LEUVEN_1": (29, 29),
    "LEUVEN_2": (35, 34),
    "MAX_MUN": (57, 52),
    "NYU": (184, 175),
    "OHSU": (28, 26),
    "OLIN": (36, 34),
    "PITT": (57, 56),
    "SBL": (30, 30),
    "SDSU": (36, 36),
    "STANFORD": (40, 39),
    "TRINITY": (49, 47),
    "UCLA_1": (82, 72),
    "UCLA_2": (27, 26),
    "UM_1": (110, 106),
    "UM_2": (35, 34),
    "USM": (101, 71),
    "YALE": (56, 56),
}


def _copy_raw_phenotype() -> Path:
    """Copie le CSV téléchargé par nilearn vers data/raw, sans le filtrer."""
    source = NILEARN_DIR / "ABIDE_pcp" / PHENO_NAME
    if not source.is_file():
        raise FileNotFoundError(
            f"Nilearn n'a pas écrit le phénotype attendu : {source}"
        )
    RAW.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, PHENO_CSV)
    return PHENO_CSV


def _site_table(pheno: pd.DataFrame, n_series: pd.Series) -> pd.DataFrame:
    no_file = pheno["FILE_ID"].astype(str).str.strip().eq("no_filename")
    rows = []
    sites = sorted(set(PUBLISHED) | set(pheno["SITE_ID"].dropna().astype(str)))
    for site in sites:
        published_n, published_with_file = PUBLISHED.get(site, (0, 0))
        at_site = pheno["SITE_ID"].astype(str).eq(site)
        n_pheno = int(at_site.sum())
        n_with_file = int((at_site & ~no_file).sum())
        n_got = int(n_series.get(site, 0))
        short_pheno = n_pheno != published_n
        short_series = n_got != n_with_file or n_got != published_with_file
        rows.append(
            {
                "site": site,
                "published": published_n,
                "phenotype": n_pheno,
                "with_filename": n_with_file,
                "time_series": n_got,
                "incomplete": short_pheno or short_series,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print("Téléchargement ABIDE I (CPAC, rois_cc200, filt_noglobal).")
    print("Environ 1000 petits fichiers : cela peut prendre un moment.")
    print(f"Cache nilearn : {NILEARN_DIR}")

    abide = fetch_abide_pcp(
        data_dir=str(NILEARN_DIR),
        pipeline="cpac",
        derivatives=["rois_cc200"],
        band_pass_filtering=True,
        global_signal_regression=False,
        quality_checked=False,
    )
    _copy_raw_phenotype()

    returned = abide.phenotypic
    if "FILE_ID" not in returned.columns or "SITE_ID" not in returned.columns:
        raise KeyError(
            "Colonnes FILE_ID / SITE_ID absentes du phénotype renvoyé "
            f"par nilearn. Colonnes : {list(returned.columns)}"
        )
    if len(returned) != len(abide.rois_cc200):
        raise RuntimeError(
            "Nilearn n'a pas renvoyé une série par sujet "
            f"({len(returned)} lignes, {len(abide.rois_cc200)} séries)."
        )

    series: dict[str, object] = {}
    sites_of_series: list[str] = []
    for file_id, site, values in zip(
        returned["FILE_ID"], returned["SITE_ID"], abide.rois_cc200
    ):
        key = str(file_id).strip()
        if key == "no_filename" or key == "" or key == "nan":
            raise RuntimeError(f"Série téléchargée sans FILE_ID valide : {file_id!r}")
        if key in series:
            raise RuntimeError(f"FILE_ID en double : {key}")
        series[key] = values
        sites_of_series.append(str(site))

    with SERIES_PKL.open("wb") as handle:
        pickle.dump(series, handle, protocol=4)

    pheno = pd.read_csv(PHENO_CSV)
    n_series = pd.Series(sites_of_series).value_counts()
    table = _site_table(pheno, n_series)

    print()
    print(f"Phénotype brut : {PHENO_CSV}")
    print(f"  lignes : {len(pheno)}")
    print(f"Séries temporelles : {SERIES_PKL}")
    print(f"  sujets : {len(series)}")
    first = next(iter(series.values()))
    lengths = [len(values) for values in series.values()]
    print(
        f"  forme du premier tableau : {getattr(first, 'shape', None)} "
        f"(longueurs min/max : {min(lengths)}/{max(lengths)})"
    )
    print()
    print("Sujets par site")
    print(
        f"{'site':<12} {'publie':>7} {'pheno':>7} {'fichier':>8} {'series':>7}"
    )
    for row in table.itertuples(index=False):
        flag = "  <-- incomplet" if row.incomplete else ""
        print(
            f"{row.site:<12} {row.published:7d} {row.phenotype:7d} "
            f"{row.with_filename:8d} {row.time_series:7d}{flag}"
        )

    incomplete = table.loc[table["incomplete"], "site"].tolist()
    print()
    if incomplete:
        print("ATTENTION : site(s) incomplet(s) : " + ", ".join(incomplete))
        print(
            "Soit le CSV n'a pas l'effectif publié, soit nilearn a ramené "
            "moins de séries que de sujets qui ont un FILE_ID. "
            "C'est le problème connu de fetch_abide_pcp : le téléchargement "
            "ne couvre pas toujours tout un site."
        )
    else:
        no_file = int(
            pheno["FILE_ID"].astype(str).str.strip().eq("no_filename").sum()
        )
        print(
            "Aucun site incomplet. "
            f"{no_file} sujets ont FILE_ID = no_filename : "
            "la release PCP n'a pas de fichier prétraité pour eux. "
            "Ce n'est pas un téléchargement coupé. "
            "L'étape 3 les journalisera dans exclusions_log.csv."
        )


if __name__ == "__main__":
    main()
