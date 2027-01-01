import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from .config import OUTPUT_DIR, TSA_LABEL, CONTROL_LABEL
from .statistics_utils import cliffs_delta_from_u, interpret_delta, add_fdr

def compare_diagnosis_global(df, features, target_col):
    print("\n" + "=" * 75)
    print("COMPARAISON GLOBALE TSA VS CONTROLES")
    print("=" * 75)

    tsa = df[df[target_col] == TSA_LABEL]
    control = df[df[target_col] == CONTROL_LABEL]

    rows = []

    for i, feature in enumerate(features, start=1):
        x = tsa[feature].dropna().to_numpy()
        y = control[feature].dropna().to_numpy()

        if len(x) < 2 or len(y) < 2:
            continue

        test = mannwhitneyu(x, y, alternative="two-sided")
        delta = cliffs_delta_from_u(x, y, test.statistic)

        rows.append({
            "Feature": feature,
            "N_TSA": len(x),
            "N_Control": len(y),
            "Mean_TSA": np.mean(x),
            "Mean_Control": np.mean(y),
            "Median_TSA": np.median(x),
            "Median_Control": np.median(y),
            "Difference_Mean_TSA_Control": np.mean(x) - np.mean(y),
            "Cliffs_Delta": delta,
            "Effect_Size": interpret_delta(delta),
            "Direction": (
                "TSA > Controle" if delta > 0
                else "TSA < Controle" if delta < 0
                else "Pas de difference"
            ),
            "p_value": test.pvalue
        })

        if i % 100 == 0:
            print(f"Features analysees : {i}/{len(features)}")

    results = pd.DataFrame(rows)

    if results.empty:
        print("Aucun test global n'a pu etre calcule.")
        return results

    results = add_fdr(results, "p_value", "p_FDR")
    results = results.sort_values(["p_FDR", "p_value"])

    results.to_csv(
        OUTPUT_DIR / "diagnosis_TSA_vs_Control_global.csv", index=False
    )

    print("\nNombre de tests :", len(results))
    print("Significatifs apres FDR :", int(results["significant_FDR"].sum()))
    print("\nTop 20 features :")
    print(results.head(20).to_string(index=False))

    return results
