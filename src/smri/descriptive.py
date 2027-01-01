import numpy as np
import pandas as pd
from .config import OUTPUT_DIR

def descriptive_analyses(df, features, site_col, target_col):
    print("\n" + "=" * 75)
    print("STATISTIQUES DESCRIPTIVES")
    print("=" * 75)

    descriptive_global = df[features].describe().T
    descriptive_global["missing_count"] = df[features].isna().sum()
    descriptive_global["missing_percent"] = (
        df[features].isna().mean() * 100
    )

    # Descriptif par diagnostic.
    descriptive_diagnosis = (
        df.groupby(target_col)[features]
        .agg(["count", "mean", "std", "median", "min", "max"])
    )
    descriptive_diagnosis.columns = [
        f"{feature}_{stat}"
        for feature, stat in descriptive_diagnosis.columns
    ]
    descriptive_diagnosis = descriptive_diagnosis.reset_index()

    # Descriptif par site.
    descriptive_site = (
        df.groupby(site_col)[features]
        .agg(["count", "mean", "std", "median"])
    )
    descriptive_site.columns = [
        f"{feature}_{stat}"
        for feature, stat in descriptive_site.columns
    ]
    descriptive_site = descriptive_site.reset_index()

    descriptive_global.to_csv(
        OUTPUT_DIR / "descriptive_global_800_features.csv"
    )
    descriptive_diagnosis.to_csv(
        OUTPUT_DIR / "descriptive_by_diagnosis.csv", index=False
    )
    descriptive_site.to_csv(
        OUTPUT_DIR / "descriptive_by_site.csv", index=False
    )

    missing = pd.DataFrame({
        "Feature": features,
        "Missing_Count": df[features].isna().sum().values,
        "Missing_Percent": (df[features].isna().mean() * 100).values
    }).sort_values("Missing_Percent", ascending=False)

    missing.to_csv(OUTPUT_DIR / "missing_values_by_feature.csv", index=False)

    print("\nTop 15 features avec le plus de valeurs manquantes :")
    print(missing.head(15).to_string(index=False))

    return descriptive_global, descriptive_diagnosis, descriptive_site, missing
