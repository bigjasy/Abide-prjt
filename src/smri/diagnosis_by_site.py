import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from .config import OUTPUT_DIR, TSA_LABEL, CONTROL_LABEL
from .statistics_utils import cliffs_delta_from_u, interpret_delta

def compare_diagnosis_within_sites(df, features, site_col, target_col):
    print("\n" + "=" * 75)
    print("COMPARAISON TSA VS CONTROLES DANS CHAQUE SITE")
    print("=" * 75)

    rows = []
    sites = sorted(df[site_col].dropna().unique())

    for site_index, site_name in enumerate(sites, start=1):
        site_df = df[df[site_col] == site_name]
        site_tsa = site_df[site_df[target_col] == TSA_LABEL]
        site_control = site_df[site_df[target_col] == CONTROL_LABEL]

        print(
            f"\nSite {site_index}/{len(sites)} : {site_name} | "
            f"TSA={len(site_tsa)} | Controle={len(site_control)}"
        )

        for feature in features:
            x = site_tsa[feature].dropna().to_numpy()
            y = site_control[feature].dropna().to_numpy()

            # Seuil de taille de groupe conserve de ton code initial.
            if len(x) < 5 or len(y) < 5:
                continue

            test = mannwhitneyu(x, y, alternative="two-sided")
            delta = cliffs_delta_from_u(x, y, test.statistic)

            rows.append({
                "SITE_ID": site_name,
                "Feature": feature,
                "N_TSA": len(x),
                "N_Control": len(y),
                "Mean_TSA": np.mean(x),
                "Mean_Control": np.mean(y),
                "Median_TSA": np.median(x),
                "Median_Control": np.median(y),
                "Difference_Mean": np.mean(x) - np.mean(y),
                "Cliffs_Delta": delta,
                "Effect_Size": interpret_delta(delta),
                "Direction": (
                    "TSA > Controle" if delta > 0
                    else "TSA < Controle" if delta < 0
                    else "Pas de difference"
                ),
                "p_value": test.pvalue
            })

    results = pd.DataFrame(rows)

    if results.empty:
        print("Aucune comparaison par site avec au moins 5 sujets par groupe.")
        return results

    # Deux corrections fournies :
    # 1. FDR par site, comme dans ton code initial.
    # 2. FDR globale sur tous les tests site-feature, plus stricte.
    results["p_FDR_within_site"] = np.nan
    for site_name, indices in results.groupby("SITE_ID").groups.items():
        valid_p = results.loc[indices, "p_value"].notna()
        valid_indices = results.loc[indices].index[valid_p]

        if len(valid_indices):
            results.loc[valid_indices, "p_FDR_within_site"] = multipletests(
                results.loc[valid_indices, "p_value"],
                method="fdr_bh"
            )[1]

    results["significant_FDR_within_site"] = (
        results["p_FDR_within_site"] < 0.05
    )

    valid = results["p_value"].notna()
    results["p_FDR_global_all_sites"] = np.nan
    if valid.any():
        results.loc[valid, "p_FDR_global_all_sites"] = multipletests(
            results.loc[valid, "p_value"],
            method="fdr_bh"
        )[1]

    results["significant_FDR_global"] = (
        results["p_FDR_global_all_sites"] < 0.05
    )

    results = results.sort_values(
        ["SITE_ID", "p_FDR_within_site", "p_value"]
    )

    results.to_csv(
        OUTPUT_DIR / "diagnosis_comparison_within_each_site.csv",
        index=False
    )

    print("\nNombre total de tests :", len(results))
    print(
        "Significatifs avec FDR par site :",
        int(results["significant_FDR_within_site"].sum())
    )
    print(
        "Significatifs avec FDR globale :",
        int(results["significant_FDR_global"].sum())
    )

    return results
