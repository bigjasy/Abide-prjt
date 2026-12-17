# Détection de l'autisme par IRM (ABIDE I)

Projet d'équipe de 5 personnes. Objectif : prédire le diagnostic TSA (autisme) à partir
de l'IRM structurelle (sMRI) et fonctionnelle (rs-fMRI), puis ajouter les données
phénotypiques (âge, sexe, QI). Données : ABIDE I, 18 sites.

## Qui fait quoi
| # | Rôle | Dossier |
|---|------|---------|
| 1 | Chef de projet + données + validation (avec #5) | `src/data/`, `src/evaluation/` |
| 2 | sMRI | `src/smri/` |
| 3 | rs-fMRI | `src/fmri/` |
| 4 | Phénotype + fusion | `src/fusion/` |
| 5 | Validation + interprétation (avec #1) | `src/evaluation/`, `src/interpretation/` |

## Ce qui est déjà prêt (dans `data/processed/`)
| Fichier | Contenu |
|---------|---------|
| `master_table.csv` | 856 sujets retenus : site, diagnostic (`label` : 1 = TSA, 0 = témoin), âge, sexe (1 = femme), QI, latéralité, mouvement |
| `folds.csv` | Les 18 plis : un site = un pli |
| `exclusions_log.csv` | Les sujets exclus et pourquoi |
| `data_report.txt` | Effectifs par site et par classe |
| `variable_dictionary.md` | Explication de chaque colonne |
| `features_phenotype.csv` | Âge, sexe, QI (modèle M0) |

**Score à battre : AUC = 0.594** (modèle phénotype seul, validé sur des sites jamais vus).

## Les 5 règles à respecter
1. **Mêmes plis pour tout le monde** : utilisez seulement `folds.csv`. Ne faites jamais votre propre découpage.
2. **Format de vos caractéristiques** : un fichier CSV, une ligne par sujet, la première colonne s'appelle `subject_id`.
3. **Pas de fuite de données** : ComBat, normalisation et imputation se font uniquement sur les sites d'entraînement, jamais sur tout le jeu de données.
4. **Jamais ADOS, ADI-R ou SRS en entrée** : ils ont servi à faire le diagnostic.
5. **Pas de données dans Git** : seuls le code et `data/processed/` sont dans le dépôt.

## Pour évaluer votre modèle
Utilisez le code partagé `src/evaluation/evaluate.py` : il fait la validation leave-site-out
(on entraîne sur 17 sites, on teste sur le 18e, et on répète). Ne réécrivez pas votre propre évaluation,
sinon les résultats ne sont pas comparables.

## Installation (une seule fois)

**Avant de commencer** : installez [Python 3.10 ou plus](https://www.python.org/downloads/) (cochez « Add Python to PATH ») et [Git](https://git-scm.com/downloads).
Acceptez aussi l'invitation GitHub reçue par mail.

**1. Récupérer le projet** (dans un terminal, dans le dossier où vous voulez le mettre)
```
git clone https://github.com/VOTRE_NOM/Abide-prjt.git
cd Abide-prjt
```

**2. Créer l'environnement Python et installer les outils**

Windows :
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Mac / Linux :
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Quand l'environnement est actif, vous voyez `(.venv)` au début de la ligne du terminal.
À chaque nouvelle session de travail, refaites seulement la ligne `activate`, ".venv\Scripts\activate" pour windows ou "source .venv/bin/activate" sur Mac.

**3. Vérifier que tout marche**
```
python src/evaluation/test_evaluate.py
```
Si le test se termine sans erreur, vous êtes prêt.

**Rôle 3 seulement (rs-fMRI)** : il vous faut aussi les séries temporelles.
Téléchargez `abide_cc200_timeseries.pkl` via le lien Drive et placez-le dans `data/raw/`.
Les autres rôles n'en ont pas besoin.

```
Ouvrez une Pull Request sur GitHub. Un autre membre la relit avant de fusionner dans `master`.
Ne travaillez jamais directement sur `master`.

## Choix faits par l'équipe
- Sites CMU et OHSU exclus (trop de mouvement, ou séries trop courtes).
- Mouvement moyen maximal : 0.2 mm.
- QI manquant : remplacé par la médiane des sites d'entraînement.
- ComBat sur un site jamais vu : on applique l'effet moyen des sites d'entraînement.

## Rôle 5 : validation finale et interprétation
Code dans `src/evaluation/` (validation) et `src/interpretation/` (interprétation).
Rapport LaTeX dans `rapport/` (`rapport_role5.tex`, figures dans `rapport/figures/`,
tableaux générés dans `rapport/tables/`) : à compiler sur Overleaf.

```
python src/evaluation/feature_sets.py              # features_smri / m2 / m4 / motion (hors Git)
python src/evaluation/test_nested.py               # tests de la validation imbriquée
python src/evaluation/test_permutations.py         # tests de la fusion des permutations
python src/evaluation/run_nested.py --model all --n-jobs 4
python src/evaluation/compare_models.py            # DeLong, bootstrap apparié, sous-groupes
python src/interpretation/fmri_connectivity.py     # connexions CC200 (M1)
python src/interpretation/smri_importance.py       # importance par permutation (sMRI)
python src/interpretation/phenotype_effects.py
python src/interpretation/site_effect.py
```

- **Validation imbriquée** (`nested.py`) : le choix du modèle et du seuil se fait dans une
  boucle leave-site-out interne aux 17 sites d'entraînement ; le 18e site ne sert qu'au test.
  Les chiffres à citer sont dans `results/role5/nested_<modèle>_summary.json`.
- **Permutations par blocs** : 5 blocs de 200, une graine par bloc, chaque bloc enregistré dès
  qu'il est fini (Drive sur Colab : `notebooks/role5_permutations_colab.ipynb`).
  ```
  python src/evaluation/permutation_blocks.py --model m1 --block 0 --out-dir <dossier Drive>
  python src/evaluation/merge_permutations.py --model m1 --dir <dossier Drive>
  ```
  p = (nombre de permutations ≥ AUC observée + 1) / 1001.
- Prédictions imbriquées : `data/processed/role5/` ; résultats : `results/role5/`.