import pandas as pd
from .config import OUTPUT_DIR

def export_excel(
    descriptive_global,
    descriptive_diagnosis,
    descriptive_site,
    missing,
    diagnosis_results,
    site_results,
    within_site_results,
    contingency,
    proportions,
    chi_summary
):
    output_excel = OUTPUT_DIR / "ABIDE_800_features_EDA_comparisons.xlsx"

    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        descriptive_global.to_excel(
            writer, sheet_name="Global_Descriptive"
        )
        descriptive_diagnosis.to_excel(
            writer, sheet_name="By_Diagnosis", index=False
        )
        descriptive_site.to_excel(
            writer, sheet_name="By_Site", index=False
        )
        missing.to_excel(
            writer, sheet_name="Missing_Values", index=False
        )
        diagnosis_results.to_excel(
            writer, sheet_name="TSA_vs_Control", index=False
        )
        site_results.to_excel(
            writer, sheet_name="Site_Comparison", index=False
        )
        within_site_results.to_excel(
            writer, sheet_name="Diagnosis_by_Site", index=False
        )
        contingency.to_excel(
            writer, sheet_name="Site_Diagnosis_Counts"
        )
        proportions.to_excel(
            writer, sheet_name="Site_Diagnosis_Percentages"
        )
        chi_summary.to_excel(
            writer, sheet_name="Chi2_CramersV", index=False
        )

    print("\nFichier Excel cree :", output_excel)
