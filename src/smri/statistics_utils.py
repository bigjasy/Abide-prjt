import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

def cliffs_delta_from_u(x, y, u_statistic):
    """
    Cliff's delta calcule a partir du U de Mann-Whitney.
    Ici x = TSA et y = controles.
    Avec le U correspondant au premier echantillon :
        delta = 2*U/(n_TSA*n_control) - 1
    Les ex aequo sont traites avec un poids de 0.5 via le U.
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    return (2.0 * float(u_statistic) / (n1 * n2)) - 1.0

def interpret_delta(delta):
    if pd.isna(delta):
        return "Indetermine"
    value = abs(delta)
    if value < 0.147:
        return "Negligeable"
    elif value < 0.33:
        return "Faible"
    elif value < 0.474:
        return "Moderee"
    return "Forte"

def add_fdr(results, p_col="p_value", output_col="p_FDR"):
    """Correction Benjamini-Hochberg sur les p-values non manquantes."""
    results = results.copy()
    results[output_col] = np.nan
    valid = results[p_col].notna()

    if valid.any():
        results.loc[valid, output_col] = multipletests(
            results.loc[valid, p_col].astype(float),
            method="fdr_bh"
        )[1]

    results["significant_FDR"] = results[output_col] < 0.05
    return results
