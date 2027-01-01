
import numpy as np
import pandas as pd

from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests


def compare_sites(df, features, site_col):
    """
    Compare les distributions des features entre les sites
    avec le test de Kruskal-Wallis.

    Les features constantes sont conservées dans les résultats,
    mais aucun test n'est effectué pour celles-ci.
    """

    results = []

    for i, feature in enumerate(features, start=1):

        groups = []

        for site in df[site_col].dropna().unique():

            values = df.loc[
                df[site_col] == site, feature
            ].dropna().values

            if len(values) > 0:
                groups.append(values)

        # Au moins deux groupes non vides sont nécessaires
        if len(groups) < 2:
            results.append({
                "Feature": feature,
                "H_statistic": np.nan,
                "p_value": np.nan,
                "p_FDR": np.nan,
                "significant_FDR": False,
                "Status": "Insufficient groups"
            })
            continue

        # Vérifier si toutes les observations sont identiques
        all_values = np.concatenate(groups)

        if np.unique(all_values).size <= 1:
            results.append({
                "Feature": feature,
                "H_statistic": np.nan,
                "p_value": np.nan,
                "p_FDR": np.nan,
                "significant_FDR": False,
                "Status": "Constant feature"
            })
            continue

        try:
            test = kruskal(*groups)

            results.append({
                "Feature": feature,
                "H_statistic": test.statistic,
                "p_value": test.pvalue,
                "p_FDR": np.nan,
                "significant_FDR": False,
                "Status": "Test performed"
            })

        except ValueError:
            results.append({
                "Feature": feature,
                "H_statistic": np.nan,
                "p_value": np.nan,
                "p_FDR": np.nan,
                "significant_FDR": False,
                "Status": "Test not applicable"
            })

        if i % 100 == 0:
            print(f"Features analysees : {i}/{len(features)}")

    results_df = pd.DataFrame(results)

    # Correction des tests multiples : uniquement les p-values valides
    valid = results_df["p_value"].notna()

    if valid.any():

        reject, adjusted_p, _, _ = multipletests(
            results_df.loc[valid, "p_value"],
            method="fdr_bh"
        )

        results_df.loc[valid, "p_FDR"] = adjusted_p
        results_df.loc[valid, "significant_FDR"] = reject

    print("\nNombre total de features :", len(features))
    print(
        "Features constantes :",
        (results_df["Status"] == "Constant feature").sum()
    )
    print(
        "Tests realises :",
        (results_df["Status"] == "Test performed").sum()
    )
    print(
        "Significatives apres FDR :",
        results_df["significant_FDR"].sum()
    )

    return results_df
