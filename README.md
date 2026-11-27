# Détection de l'autisme (TSA) à partir de l'IRM — ABIDE I

Projet étudiant (5 personnes). On prédit le diagnostic TSA / contrôle à partir de
l'IRM structurelle, de l'IRM fonctionnelle de repos, et de quelques variables
phénotypiques, sur le jeu public **ABIDE I**.

Le cahier des charges complet vise une équipe de recherche sur 12 mois. Ici le
périmètre est réduit : pas de prétraitement IRM depuis les images brutes, pas de
dMRI, pas de validation externe HBN (objectif bonus seulement).

## Périmètre

- Données : **ABIDE I** (ABIDE II plus tard, en option).
- Phénotype : âge, sexe, QI, latéralité, mouvement de tête.
- sMRI : volumes, épaisseur corticale, surface (rôle 2).
- rs-fMRI : séries temporelles d'atlas **CC200** (pipeline CPAC), puis matrices
  de connectivité (rôle 3).
- Modèles : M0 (phénotype), M1-sMRI, M1-fMRI, M2 (fusion précoce), M4 (fusion tardive).
- Validation : **leave-site-out** (un site = un pli).

## Règles d'équipe (obligatoires)

1. **Même sujets, mêmes plis pour tout le monde.** La liste est
   `data/processed/master_table.csv` et `data/processed/folds.csv`.
   Un site = un pli. Ne pas refaire un autre découpage.
2. **Jamais ADOS, ADI-R ou SRS en entrée d'un modèle**, et jamais dans
   `master_table.csv`. Ces scores ont servi à poser le diagnostic : les utiliser
   serait une fuite d'étiquette. Le SRS peut servir ensuite, dans une analyse
   séparée, pas comme feature.
3. **Chaque sujet exclu est journalisé** avec une raison dans
   `data/processed/exclusions_log.csv`.
4. **Format des features :** un CSV, une ligne par sujet, première colonne
   `subject_id` (égal à `FILE_ID` d'ABIDE).
5. **ComBat et régression des confondeurs uniquement dans le pli
   d'entraînement**, jamais sur tout le jeu d'un coup. Le code partagé est
   `src/evaluation/evaluate.py`.
6. **Pas de données dans Git.** `data/raw/`, `data/interim/`, `*.pkl`, `*.nii`,
   `*.nii.gz` et `.venv/` sont ignorés. On versionne le code et
   `data/processed/` (tableaux, pas les images).

## Rôles

| # | Rôle | Livrable principal |
|---|------|--------------------|
| 1 | Chef de projet + données + validation (avec #5) | `master_table.csv`, `folds.csv`, dictionnaire, module d'évaluation |
| 2 | sMRI | `features_smri.csv`, modèle M1-sMRI |
| 3 | rs-fMRI | `features_fmri.csv`, modèle M1-fMRI |
| 4 | Phénotype + fusion | M0, M2, M4 |
| 5 | Validation + interprétation (avec #1) | Résultats, ablation, SHAP, rapport |

## Installation

Python 3.10 ou plus récent. Depuis la racine du dépôt :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Sous macOS / Linux :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Comment lancer (rôle 1)

```powershell
.\.venv\Scripts\Activate.ps1
python src/data/01_download_abide.py
python src/data/02_build_master_table.py
```

- `01_download_abide.py` télécharge le phénotype ABIDE I et les séries
  temporelles CC200 (CPAC) dans `data/raw/`. Le téléchargement est long.
- `02_build_master_table.py` écrit `master_table.csv`, `exclusions_log.csv`,
  `folds.csv` et `data_report.txt` dans `data/processed/`.

Les scripts des étapes suivantes seront ajoutés dans les mêmes dossiers
(`src/smri`, `src/fmri`, `src/fusion`, `src/evaluation`).

## Arborescence

```
src/data            téléchargement et tableau maître
src/smri            features et modèle structurels
src/fmri            connectivité et modèle fonctionnel
src/fusion          M0, fusion précoce, fusion tardive
src/evaluation      leave-site-out, ComBat, bootstrap (partagé #1 et #5)
src/interpretation  SHAP, résultats par sexe et par site
data/raw            téléchargement brut (non versionné)
data/interim        fichiers intermédiaires (non versionné)
data/processed      tableaux partagés avec l'équipe (versionné)
notebooks           explorations
reports             rapport et figures
```

## Ce qu'on partage dans le groupe

Après l'étape données, envoyer le contenu de `data/processed/` :
`master_table.csv`, `exclusions_log.csv`, `folds.csv`, `data_report.txt`,
`variable_dictionary.md`.
