"""Point d'entree de l'EDA sMRI ABIDE."""
import warnings
from .config import OUTPUT_DIR, FIG_DIR
from .data_loader import load_dataset
from .site_diagnosis import analyse_site_diagnosis
from .descriptive import descriptive_analyses
from .diagnosis_global import compare_diagnosis_global
from .site_comparison import compare_sites
from .diagnosis_by_site import compare_diagnosis_within_sites
from .visualizations import create_visualizations
from .exports import export_excel


def main():
    df, features, site_col, target_col = load_dataset()

    contingency, proportions, chi_summary = analyse_site_diagnosis(
        df, site_col, target_col
    )
    descriptive_global, descriptive_diagnosis, descriptive_site, missing = (
        descriptive_analyses(df, features, site_col, target_col)
    )
    diagnosis_results = compare_diagnosis_global(df, features, target_col)
    site_results = compare_sites(df, features, site_col)
    within_site_results = compare_diagnosis_within_sites(
        df, features, site_col, target_col
    )

    create_visualizations(
        df, features, site_col, target_col,
        diagnosis_results, site_results, missing
    )
    export_excel(
        descriptive_global, descriptive_diagnosis, descriptive_site,
        missing, diagnosis_results, site_results, within_site_results,
        contingency, proportions, chi_summary
    )

    print("\n" + "=" * 75)
    print("ANALYSES TERMINEES")
    print("=" * 75)
    print("Participants :", len(df))
    print("Sites :", df[site_col].nunique())
    print("Features :", len(features))
    print("Resultats statistiques :", OUTPUT_DIR.resolve())
    print("Visualisations :", FIG_DIR.resolve())


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
