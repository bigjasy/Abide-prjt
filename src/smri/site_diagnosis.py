import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from .config import OUTPUT_DIR, FIG_DIR

def analyse_site_diagnosis(df, site_col, target_col):
    print("\n" + "=" * 75)
    print("REPARTITION SITE x DIAGNOSTIC")
    print("=" * 75)

    contingency = pd.crosstab(df[site_col], df[target_col])
    proportions = pd.crosstab(
        df[site_col], df[target_col], normalize="index"
    ) * 100

    print("\nEffectifs par site et diagnostic :")
    print(contingency)
    print("\nProportions par site (%) :")
    print(proportions.round(2))

    chi2, p_value, dof, expected = chi2_contingency(contingency)

    n = contingency.to_numpy().sum()
    r, k = contingency.shape
    denominator = n * min(r - 1, k - 1)
    cramers_v = np.sqrt(chi2 / denominator) if denominator > 0 else np.nan

    chi_summary = pd.DataFrame([{
        "Chi2": chi2,
        "p_value": p_value,
        "Degrees_of_freedom": dof,
        "Minimum_expected_count": expected.min(),
        "Cramers_V": cramers_v,
        "N": n
    }])

    print("\nTest du chi-deux :")
    print(chi_summary.to_string(index=False))

    contingency.to_csv(OUTPUT_DIR / "site_diagnosis_counts.csv")
    proportions.to_csv(OUTPUT_DIR / "site_diagnosis_percentages.csv")
    chi_summary.to_csv(OUTPUT_DIR / "site_diagnosis_chi2_cramers_v.csv", index=False)

    # Visualisation effectifs empiles.
    ax = contingency.plot(
        kind="bar",
        stacked=True,
        figsize=(14, 6)
    )
    ax.set_title("Nombre de participants par site et diagnostic")
    ax.set_xlabel("Site")
    ax.set_ylabel("Nombre de participants")
    ax.legend(title="DX_GROUP", labels=["TSA (1)", "Controle (2)"])
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "site_diagnosis_counts.png", dpi=180)
    plt.close()

    # Visualisation proportions.
    ax = proportions.plot(
        kind="bar",
        stacked=True,
        figsize=(14, 6)
    )
    ax.set_title("Proportion TSA / controles dans chaque site")
    ax.set_xlabel("Site")
    ax.set_ylabel("Pourcentage (%)")
    ax.legend(title="DX_GROUP", labels=["TSA (1)", "Controle (2)"])
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "site_diagnosis_percentages.png", dpi=180)
    plt.close()

    return contingency, proportions, chi_summary
