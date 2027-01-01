import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .config import FIG_DIR, HIST_DIR, BOX_DIAG_DIR, BOX_SITE_DIR, TSA_LABEL, CONTROL_LABEL, TOP_N_PLOTS, TOP_N_BOX_DIAGNOSIS, TOP_N_BOX_SITES, TOP_N_CORRELATION

def save_barplot_counts(series, title, xlabel, ylabel, output_path, rotation=45):
    plt.figure(figsize=(13, 6))
    series.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

def create_visualizations(
    df, features, site_col, target_col,
    diagnosis_results, site_results, missing_results
):
    print("\n" + "=" * 75)
    print("CREATION DES VISUALISATIONS")
    print("=" * 75)

    # --------------------------------------------------------
    # 9.1 Repartition des diagnostics
    # --------------------------------------------------------
    diagnosis_counts = df[target_col].map({
        TSA_LABEL: "TSA",
        CONTROL_LABEL: "Controle"
    }).value_counts()

    plt.figure(figsize=(7, 5))
    plt.bar(
        diagnosis_counts.index.astype(str),
        diagnosis_counts.values
    )
    plt.title("Repartition des participants par diagnostic")
    plt.xlabel("Diagnostic")
    plt.ylabel("Nombre de participants")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "diagnosis_distribution.png", dpi=180)
    plt.close()

    # --------------------------------------------------------
    # 9.2 Nombre de participants par site
    # --------------------------------------------------------
    site_counts = df[site_col].value_counts().sort_values(ascending=False)
    save_barplot_counts(
        site_counts,
        "Nombre de participants par site",
        "Site",
        "Nombre de participants",
        FIG_DIR / "participants_by_site.png",
        rotation=55
    )

    # --------------------------------------------------------
    # 9.3 Valeurs manquantes
    # --------------------------------------------------------
    missing_top = missing_results.head(30).sort_values(
        "Missing_Percent", ascending=True
    )
    plt.figure(figsize=(10, 9))
    plt.barh(
        missing_top["Feature"],
        missing_top["Missing_Percent"]
    )
    plt.xlabel("Valeurs manquantes (%)")
    plt.title("30 features avec le plus de valeurs manquantes")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_missing_features.png", dpi=180)
    plt.close()

    # --------------------------------------------------------
    # 9.4 Histogrammes des features les plus differenciees
    # --------------------------------------------------------
    if not diagnosis_results.empty:
        top_features = (
            diagnosis_results.sort_values("p_FDR")
            ["Feature"].head(TOP_N_PLOTS).tolist()
        )
    else:
        top_features = features[:TOP_N_PLOTS]

    label_map = {TSA_LABEL: "TSA", CONTROL_LABEL: "Controle"}
    plot_df = df.copy()
    plot_df["Diagnosis_Label"] = plot_df[target_col].map(label_map)

    for feature in top_features:
        plt.figure(figsize=(9, 5))
        sns.histplot(
            data=plot_df,
            x=feature,
            hue="Diagnosis_Label",
            stat="density",
            common_norm=False,
            kde=True,
            element="step",
            fill=False
        )
        plt.title(f"Distribution de {feature} : TSA vs Controle")
        plt.xlabel(feature)
        plt.ylabel("Densite")
        plt.tight_layout()
        plt.savefig(HIST_DIR / f"{feature}.png", dpi=150)
        plt.close()

    print(f"Histogrammes generes : {len(top_features)}")

    # --------------------------------------------------------
    # 9.5 Boxplots TSA vs controles
    # --------------------------------------------------------
    top_box_features = top_features[:TOP_N_BOX_DIAGNOSIS]

    for feature in top_box_features:
        plt.figure(figsize=(7, 5))
        sns.boxplot(
            data=plot_df,
            x="Diagnosis_Label",
            y=feature,
            hue="Diagnosis_Label",
            legend=False
        )
        plt.title(f"{feature} : TSA vs Controle")
        plt.xlabel("Diagnostic")
        plt.ylabel(feature)
        plt.tight_layout()
        plt.savefig(
            BOX_DIAG_DIR / f"{feature}_boxplot.png",
            dpi=150
        )
        plt.close()

    # --------------------------------------------------------
    # 9.6 Boxplots par site
    # --------------------------------------------------------
    if not site_results.empty:
        top_site_features = (
            site_results.sort_values("p_FDR")
            ["Feature"].head(TOP_N_BOX_SITES).tolist()
        )
    else:
        top_site_features = features[:TOP_N_BOX_SITES]

    for feature in top_site_features:
        plt.figure(figsize=(14, 6))
        sns.boxplot(
            data=df,
            x=site_col,
            y=feature
        )
        plt.title(f"Distribution de {feature} selon les sites")
        plt.xlabel("Site")
        plt.ylabel(feature)
        plt.xticks(rotation=55, ha="right")
        plt.tight_layout()
        plt.savefig(
            BOX_SITE_DIR / f"{feature}_by_site.png",
            dpi=150
        )
        plt.close()

    # --------------------------------------------------------
    # 9.7 Heatmap de correlation sur un sous-ensemble lisible
    # --------------------------------------------------------
    # 801 x 801 est tres charge : on retient les features les plus
    # associees au diagnostic (ou les premieres si aucun resultat).
    corr_features = top_features[:TOP_N_CORRELATION]

    if len(corr_features) >= 2:
        corr = df[corr_features].corr(method="spearman")

        plt.figure(figsize=(16, 13))
        sns.heatmap(
            corr,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True
        )
        plt.title(
            f"Correlation Spearman - sous-ensemble de {len(corr_features)} features"
        )
        plt.tight_layout()
        plt.savefig(FIG_DIR / "correlation_heatmap_top_features.png", dpi=200)
        plt.close()

    # --------------------------------------------------------
    # 9.8 Graphique FDR TSA vs controles
    # --------------------------------------------------------
    if not diagnosis_results.empty:
        plot_data = diagnosis_results.nsmallest(20, "p_FDR").copy()
        plot_data["minus_log10_FDR"] = -np.log10(
            plot_data["p_FDR"].clip(lower=1e-300)
        )

        plt.figure(figsize=(11, 8))
        plt.barh(
            plot_data["Feature"],
            plot_data["minus_log10_FDR"]
        )
        plt.axvline(
            -np.log10(0.05),
            linestyle="--",
            label="Seuil FDR = 0.05"
        )
        plt.xlabel("-log10(p_FDR)")
        plt.ylabel("Feature")
        plt.title("20 features les plus associees au diagnostic")
        plt.legend()
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "FDR_TSA_vs_Control_top20.png", dpi=200)
        plt.close()

    # --------------------------------------------------------
    # 9.9 Graphique FDR differences entre sites
    # --------------------------------------------------------
    if not site_results.empty:
        plot_data = site_results.nsmallest(20, "p_FDR").copy()
        plot_data["minus_log10_FDR"] = -np.log10(
            plot_data["p_FDR"].clip(lower=1e-300)
        )

        plt.figure(figsize=(11, 8))
        plt.barh(
            plot_data["Feature"],
            plot_data["minus_log10_FDR"]
        )
        plt.axvline(
            -np.log10(0.05),
            linestyle="--",
            label="Seuil FDR = 0.05"
        )
        plt.xlabel("-log10(p_FDR)")
        plt.ylabel("Feature")
        plt.title("20 features les plus differentes entre les sites")
        plt.legend()
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "FDR_site_comparison_top20.png", dpi=200)
        plt.close()

    # --------------------------------------------------------
    # 9.10 PCA exploratoire sur les 801 features
    # --------------------------------------------------------
    # Imputation et standardisation utilisees ici uniquement pour la
    # visualisation PCA, pas pour les tests statistiques.
    X = df[features].replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "Diagnosis_Label": df[target_col].map(label_map).values,
        "Site": df[site_col].values
    })

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Diagnosis_Label",
        alpha=0.75,
        s=35
    )
    plt.title(
        "PCA des features morphometriques - couleur par diagnostic\n"
        f"Variance expliquee : PC1={pca.explained_variance_ratio_[0]*100:.1f}% ; "
        f"PC2={pca.explained_variance_ratio_[1]*100:.1f}%"
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "PCA_by_diagnosis.png", dpi=180)
    plt.close()

    # PCA par site peut devenir chargee, mais utile pour examiner l'effet site.
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Site",
        alpha=0.75,
        s=30,
        palette="tab20"
    )
    plt.title("PCA des features morphometriques - couleur par site")
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
        title="Site"
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "PCA_by_site.png", dpi=180)
    plt.close()

    print("Visualisations sauvegardees dans :", FIG_DIR)
