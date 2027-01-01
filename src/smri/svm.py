# ============================================================
# ABIDE - SVM RBF SEUL - NESTED LOSO + MODELE FINAL .PKL
#
# Dataset Kaggle :
# /kaggle/input/datasets/meryemalmoumi/dataaaa/ABIDE_structural_imputed.csv
#
# 1) Evaluation Nested LOSO du SVM RBF :
#       - sans harmonisation
#       - NeuroCombat transductif
# 2) Selection finale des hyperparametres par LOSO interne
# 3) Entrainement du SVM final sur toutes les donnees
# 4) Sauvegarde d'un artefact complet .pkl :
#       imputer + selector + NeuroCombat estimates + scaler + SVM
#
# Labels :
#       DX_GROUP = 1 : TSA (y=1)
#       DX_GROUP = 2 : Controle (y=0)
#
# IMPORTANT :
# - Les resultats Nested LOSO sont l'estimation de generalisation.
# - Le modele final .pkl est ensuite entraine sur toutes les donnees.
# - NeuroCombat est TRANSDUCTIF : les donnees X non etiquetees du site
#   cible doivent etre disponibles pour l'harmonisation.
# - Un nouveau site totalement inconnu ne peut pas etre traite comme si
#   ses parametres NeuroCombat etaient deja connus.
# - Le CSV d'entree est deja impute. Si cette imputation a ete faite
#   avant la CV sur tout le dataset, il peut rester une fuite de donnees.
# ============================================================

from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

try:
    from neuroCombat import neuroCombat, neuroCombatFromTraining
except ImportError as exc:
    raise ImportError(
        "NeuroCombat absent. Installe-le avec : pip install neuroCombat"
    ) from exc


# ============================================================
# 1. CONFIGURATION KAGGLE
# ============================================================

# ============================================================
# CHEMINS EN LOCAL (WINDOWS / PYCHARM / VS CODE)
# ============================================================

DATA_FILENAME = "ABIDE_structural_imputed.csv"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / DATA_FILENAME

# Tous les resultats statistiques/CSV vont dans reports.
OUTPUT_DIR = PROJECT_ROOT / "reports" / "SVM_ABIDE_RESULTS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Seul le modele entraine (.pkl) est stocke dans src/modele.
MODEL_DIR = PROJECT_ROOT / "src" / "modele"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

SITE_COL = "SITE_ID"
TARGET_COL = "DX_GROUP"
AGE_COL = "Age"
SEX_COL = "Sex"

TSA_LABEL = 1
CONTROL_LABEL = 2

EXCLUDED_COLS = {
    "Participant", "SUB_ID", "Diagnosis", "DX_GROUP",
    "Age", "Sex", "SITE_ID", "subject_id", "site", "fold",
    "y_binary"
}

# Meme grille que le script Nested LOSO SVM/LR precedent.
SVM_GRID = [
    {"C": c, "gamma": g}
    for c in [0.1, 1, 10, 100]
    for g in ["scale", 0.001, 0.01, 0.1]
]

METHODS = [
    "WITHOUT_HARMONIZATION",
    "NEUROCOMBAT_TRANSDUCTIVE"
]

FINAL_METHOD = "NEUROCOMBAT_TRANSDUCTIVE"


# ============================================================
# 2. OUTILS
# ============================================================

def make_svm(params, probability=False):
    return SVC(
        kernel="rbf",
        C=float(params["C"]),
        gamma=params["gamma"],
        class_weight="balanced",
        probability=probability,
        random_state=RANDOM_STATE
    )


def continuous_score(model, X):
    # SVC sans probability=True : decision_function est utilise pour AUC.
    return model.decision_function(X)


def safe_covariates(train_meta, valid_meta=None):
    """Construit les covariables NeuroCombat sans valeurs manquantes."""
    if valid_meta is None:
        meta = train_meta[[SITE_COL, AGE_COL, SEX_COL]].copy()
        train_n = len(meta)
    else:
        meta = pd.concat(
            [
                train_meta[[SITE_COL, AGE_COL, SEX_COL]],
                valid_meta[[SITE_COL, AGE_COL, SEX_COL]]
            ],
            axis=0
        ).copy()
        train_n = len(train_meta)

    age = pd.to_numeric(meta[AGE_COL], errors="coerce")
    age_train = pd.to_numeric(
        train_meta[AGE_COL], errors="coerce"
    )
    age_median = age_train.median()
    if pd.isna(age_median):
        age_median = age.median()
    if pd.isna(age_median):
        age_median = 0.0

    sex = meta[SEX_COL].astype("string").fillna("Unknown").astype(str)

    covars = pd.DataFrame({
        SITE_COL: meta[SITE_COL].astype(str).values,
        AGE_COL: age.fillna(age_median).astype(float).values,
        SEX_COL: sex.values
    })

    return covars.reset_index(drop=True), train_n


def run_neurocombat_transductive(
    X_train, X_valid, train_meta, valid_meta
):
    """Combat ajuste sur train + X validation (sans y validation)."""
    X_all = np.vstack([X_train, X_valid])
    covars, n_train = safe_covariates(train_meta, valid_meta)

    combat_result = neuroCombat(
        dat=X_all.T,
        covars=covars,
        batch_col=SITE_COL,
        categorical_cols=[SEX_COL],
        continuous_cols=[AGE_COL]
    )

    X_h = np.asarray(combat_result["data"]).T
    return X_h[:n_train], X_h[n_train:]


def preprocess_split(train_df, valid_df, feature_cols, method):
    """Imputation, variance, harmonisation optionnelle, scaling."""
    Xtr_raw = train_df[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )
    Xva_raw = valid_df[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    imputer = SimpleImputer(strategy="median")
    Xtr = imputer.fit_transform(Xtr_raw)
    Xva = imputer.transform(Xva_raw)

    selector = VarianceThreshold(threshold=0.0)
    Xtr = selector.fit_transform(Xtr)
    Xva = selector.transform(Xva)

    if method == "NEUROCOMBAT_TRANSDUCTIVE":
        Xtr, Xva = run_neurocombat_transductive(
            Xtr, Xva, train_df, valid_df
        )

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)

    return Xtr, Xva


def compute_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision_TSA": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Sensitivity_TSA": sensitivity,
        "Specificity_Controls": specificity,
        "F1_TSA": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "PR_AUC": average_precision_score(y_true, y_score),
        "TN": int(tn), "FP": int(fp),
        "FN": int(fn), "TP": int(tp)
    }


# ============================================================
# 3. TUNING INTERNE
# ============================================================

def prepare_inner_folds(train_df, feature_cols, method):
    folds = []
    sites = sorted(train_df[SITE_COL].astype(str).unique())

    for val_site in sites:
        inner_train = train_df[
            train_df[SITE_COL].astype(str) != val_site
        ].copy()
        inner_valid = train_df[
            train_df[SITE_COL].astype(str) == val_site
        ].copy()

        Xtr, Xva = preprocess_split(
            inner_train, inner_valid, feature_cols, method
        )

        ytr = inner_train["y_binary"].to_numpy()
        yva = inner_valid["y_binary"].to_numpy()

        folds.append((Xtr, Xva, ytr, yva, val_site))

    return folds


def tune_svm(train_df, feature_cols, method, verbose=True):
    """Choisit C et gamma selon la moyenne BA des sites internes."""
    folds = prepare_inner_folds(train_df, feature_cols, method)
    rows = []

    for i, params in enumerate(SVM_GRID, start=1):
        scores = []

        for Xtr, Xva, ytr, yva, val_site in folds:
            model = make_svm(params)
            model.fit(Xtr, ytr)
            pred = model.predict(Xva)
            scores.append(balanced_accuracy_score(yva, pred))

        mean_ba = float(np.mean(scores))
        rows.append({
            "Method": method,
            "Params": str(params),
            "Mean_Inner_Balanced_Accuracy": mean_ba,
            "N_Inner_Sites": len(scores)
        })

        if verbose:
            print(
                f"    [{i}/{len(SVM_GRID)}] "
                f"BA moyenne={mean_ba:.4f} | {params}"
            )

    tuning_df = pd.DataFrame(rows)
    best_idx = tuning_df["Mean_Inner_Balanced_Accuracy"].idxmax()
    best_params = SVM_GRID[int(best_idx)]
    best_score = float(
        tuning_df.loc[best_idx, "Mean_Inner_Balanced_Accuracy"]
    )

    return best_params, best_score, tuning_df


# ============================================================
# 4. NESTED LOSO : EVALUATION DU SVM SEUL
# ============================================================

def nested_loso_evaluation(df, feature_cols):
    site_list = sorted(df[SITE_COL].astype(str).unique())

    all_results = []
    all_predictions = []
    all_tuning = []

    for fold_no, test_site in enumerate(site_list, start=1):
        print("\n" + "=" * 78)
        print(f"FOLD EXTERNE {fold_no}/{len(site_list)} - TEST : {test_site}")
        print("=" * 78)

        outer_train = df[
            df[SITE_COL].astype(str) != test_site
        ].copy()
        outer_test = df[
            df[SITE_COL].astype(str) == test_site
        ].copy()

        y_test = outer_test["y_binary"].to_numpy()

        for method in METHODS:
            print(f"\nMethode : {method}")
            best_params, inner_ba, tune_df = tune_svm(
                outer_train, feature_cols, method
            )
            tune_df["Outer_Test_Site"] = test_site
            all_tuning.append(tune_df)

            Xtr, Xte = preprocess_split(
                outer_train, outer_test, feature_cols, method
            )
            ytr = outer_train["y_binary"].to_numpy()

            model = make_svm(best_params)
            model.fit(Xtr, ytr)

            pred = model.predict(Xte)
            score = continuous_score(model, Xte)

            metrics = compute_metrics(y_test, pred, score)
            row = {
                "Test_Site": test_site,
                "Method": method,
                "Model": "SVM_RBF",
                "Best_Params": str(best_params),
                "Inner_Mean_Balanced_Accuracy": inner_ba,
                "N_Test": len(y_test),
                **metrics
            }
            all_results.append(row)

            all_predictions.append(pd.DataFrame({
                "SITE_ID": outer_test[SITE_COL].astype(str).values,
                "y_true": y_test,
                "y_pred": pred,
                "decision_score_TSA": score,
                "Method": method
            }))

            print(
                f"  TEST {test_site}: "
                f"BA={metrics['Balanced_Accuracy']:.4f} | "
                f"AUC={metrics['ROC_AUC']:.4f} | "
                f"Sens={metrics['Sensitivity_TSA']:.4f} | "
                f"Spec={metrics['Specificity_Controls']:.4f}"
            )

    results = pd.DataFrame(all_results)
    predictions = pd.concat(all_predictions, ignore_index=True)
    tuning = pd.concat(all_tuning, ignore_index=True)

    results.to_csv(
        OUTPUT_DIR / "svm_nested_results_by_site.csv", index=False
    )
    predictions.to_csv(
        OUTPUT_DIR / "svm_nested_predictions.csv", index=False
    )
    tuning.to_csv(
        OUTPUT_DIR / "svm_nested_inner_tuning.csv", index=False
    )

    # Pooled metrics : toutes les predictions externes concatenees.
    pooled_rows = []
    for method, group in predictions.groupby("Method"):
        pooled_rows.append({
            "Method": method,
            "Model": "SVM_RBF",
            "N_Subjects": len(group),
            **compute_metrics(
                group["y_true"].to_numpy(),
                group["y_pred"].to_numpy(),
                group["decision_score_TSA"].to_numpy()
            )
        })

    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(
        OUTPUT_DIR / "svm_nested_pooled_summary.csv", index=False
    )

    metric_cols = [
        "Balanced_Accuracy", "ROC_AUC", "PR_AUC", "F1_TSA",
        "Sensitivity_TSA", "Specificity_Controls"
    ]
    site_summary = results.groupby("Method")[metric_cols].agg(
        ["mean", "std", "median"]
    )
    site_summary.to_csv(
        OUTPUT_DIR / "svm_nested_site_summary.csv"
    )

    print("\n\n===== RESULTATS POOLED SVM =====")
    print(pooled.round(4).to_string(index=False))
    print("\n===== MOYENNE DES METRIQUES PAR SITE =====")
    print(site_summary.round(4).to_string())

    return results, predictions, pooled, site_summary


# ============================================================
# 5. ENTRAINEMENT FINAL ET SAUVEGARDE .PKL
# ============================================================

def fit_final_svm_and_save(df, feature_cols):
    """
    1) Choisit C/gamma par LOSO interne sur tous les sites.
    2) Ajuste imputer/selector sur toutes les donnees.
    3) Ajuste NeuroCombat sur toutes les donnees.
    4) Ajuste scaler et SVM sur les donnees harmonisees.
    5) Sauvegarde tous les objets necessaires dans un seul .pkl.
    """
    print("\n" + "=" * 78)
    print("SELECTION DES HYPERPARAMETRES DU MODELE FINAL")
    print("=" * 78)

    best_params, inner_ba, final_tuning = tune_svm(
        df, feature_cols, FINAL_METHOD
    )
    final_tuning.to_csv(
        OUTPUT_DIR / "svm_final_model_tuning.csv", index=False
    )

    print(f"\nHyperparametres finaux : {best_params}")
    print(f"BA moyenne LOSO interne : {inner_ba:.4f}")

    X_raw = df[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )
    y = df["y_binary"].to_numpy()

    # Pretraitement final sur tous les sujets.
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)

    selector = VarianceThreshold(threshold=0.0)
    X_sel = selector.fit_transform(X_imp)

    # NeuroCombat ajuste sur toutes les donnees disponibles.
    covars, _ = safe_covariates(df)
    combat_result = neuroCombat(
        dat=X_sel.T,
        covars=covars,
        batch_col=SITE_COL,
        categorical_cols=[SEX_COL],
        continuous_cols=[AGE_COL]
    )
    X_combat = np.asarray(combat_result["data"]).T
    combat_estimates = combat_result["estimates"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combat)

    # probability=False : decision_function suffit pour classer et calculer AUC.
    svm = make_svm(best_params, probability=False)
    svm.fit(X_scaled, y)

    artifact = {
        "model_name": "SVM_RBF_ABIDE",
        "method": FINAL_METHOD,
        "model": svm,
        "imputer": imputer,
        "selector": selector,
        "combat_estimates": combat_estimates,
        "scaler": scaler,
        "feature_cols": list(feature_cols),
        "site_col": SITE_COL,
        "age_col": AGE_COL,
        "sex_col": SEX_COL,
        "target_col": TARGET_COL,
        "class_mapping": {
            "0": "Controle (DX_GROUP=2)",
            "1": "TSA (DX_GROUP=1)"
        },
        "best_params": best_params,
        "inner_mean_balanced_accuracy": inner_ba,
        "training_sites": sorted(df[SITE_COL].astype(str).unique()),
        "n_training_subjects": int(len(df)),
        "n_features_original": int(len(feature_cols)),
        "n_features_after_variance_filter": int(X_scaled.shape[1]),
        "note": (
            "NeuroCombat transductif. Pour predire de nouveaux sujets, "
            "utiliser neuroCombatFromTraining avec les covariables du "
            "site cible. Les batches/sites inconnus ne sont pas pris en "
            "charge sans procedure d'adaptation."
        )
    }

    pkl_path = MODEL_DIR / "ABIDE_SVM_RBF_NeuroCombat.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Sauvegarde des infos lisibles a cote du pickle.
    metadata = {
        "model_name": artifact["model_name"],
        "method": artifact["method"],
        "best_params": best_params,
        "inner_mean_balanced_accuracy": inner_ba,
        "n_training_subjects": len(df),
        "n_features_original": len(feature_cols),
        "n_features_after_variance_filter": int(X_scaled.shape[1]),
        "training_sites": artifact["training_sites"]
    }
    with open(OUTPUT_DIR / "ABIDE_SVM_RBF_NeuroCombat_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nModele .pkl sauvegarde : {pkl_path}")
    print("Le .pkl contient le SVM ET les objets de pretraitement/Combat.")
    return pkl_path


# ============================================================
# 6. FONCTION DE PREDICTION POUR UN NOUVEAU GROUPE DE SUJETS
# ============================================================

def predict_with_saved_artifact(pkl_path, new_subjects_df):
    """
    Exemple de prediction avec le .pkl pour un ou plusieurs sujets
    appartenant a des sites deja connus dans l'entrainement.

    new_subjects_df doit contenir :
      - les memes variables morphometriques que le dataset ;
      - SITE_ID, Age, Sex.

    Pour NeuroCombat, les sujets du site cible doivent etre fournis
    ensemble (adaptation transductive du site).
    """
    with open(pkl_path, "rb") as f:
        artifact = pickle.load(f)

    feature_cols = artifact["feature_cols"]
    missing = [c for c in feature_cols if c not in new_subjects_df.columns]
    if missing:
        raise ValueError(
            f"Variables absentes dans les nouvelles donnees : {missing[:10]}"
        )

    for col in [SITE_COL, AGE_COL, SEX_COL]:
        if col not in new_subjects_df.columns:
            raise ValueError(f"Colonne requise absente : {col}")

    X = new_subjects_df[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )
    X = artifact["imputer"].transform(X)
    X = artifact["selector"].transform(X)

    covars, _ = safe_covariates(new_subjects_df)
    combat_result = neuroCombatFromTraining(
        dat=X.T,
        covars=covars,
        estimates=artifact["combat_estimates"]
    )
    X = np.asarray(combat_result["data"]).T
    X = artifact["scaler"].transform(X)

    pred = artifact["model"].predict(X)
    decision = artifact["model"].decision_function(X)

    labels = np.where(pred == 1, "TSA", "Controle")

    return pd.DataFrame({
        "prediction_code": pred,
        "prediction_label": labels,
        "decision_score_TSA": decision
    })


# ============================================================
# 7. MAIN
# ============================================================

def main():
    print("=" * 78)
    print("ABIDE - SVM RBF SEUL - NESTED LOSO + EXPORT PKL")
    print("=" * 78)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_FILENAME} introuvable : {DATA_PATH}\n"
            "Place le CSV dans data/processed/ du projet."
        )

    print(f"Dataset local : {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    required = [SITE_COL, TARGET_COL, AGE_COL, SEX_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes requises absentes : {missing}")

    df = df.dropna(subset=[SITE_COL, TARGET_COL]).copy()
    df = df[df[TARGET_COL].isin([TSA_LABEL, CONTROL_LABEL])].copy()

    df["y_binary"] = (df[TARGET_COL] == TSA_LABEL).astype(int)

    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in EXCLUDED_COLS
    ]
    if not feature_cols:
        raise ValueError("Aucune variable numerique morphometrique trouvee.")

    df[feature_cols] = df[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    print(f"Sujets : {len(df)}")
    print(f"Sites : {df[SITE_COL].nunique()}")
    print(f"Variables morphometriques : {len(feature_cols)}")
    print(f"Classes : {df['y_binary'].value_counts().to_dict()}")
    print(f"Grille SVM : {len(SVM_GRID)} combinaisons")
    print("\nEvaluation Nested LOSO du SVM uniquement...")

    nested_loso_evaluation(df, feature_cols)

    print("\nEntrainement du modele final et export .pkl...")
    fit_final_svm_and_save(df, feature_cols)

    print("\n" + "=" * 78)
    print("TERMINE")
    print(f"Resultats CSV/statistiques : {OUTPUT_DIR}")
    print(f"Modele PKL : {MODEL_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
