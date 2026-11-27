# Dictionnaire des variables — `master_table.csv`

Tableau des sujets **conservés** après les exclusions (856 lignes, une par sujet).
La première colonne est `subject_id`. Ce fichier ne contient aucune série
temporelle : seulement l'identité, le site, le diagnostic et le phénotype
autorisé.

Source : phénotype ABIDE I `Phenotypic_V1_0b_preprocessed1.csv`, recodé par
`src/data/02_build_master_table.py`. Les sujets exclus sont dans
`exclusions_log.csv`, pas dans ce tableau.

| Colonne | Sens | Valeurs dans ce fichier | Valeurs manquantes |
|---|---|---|---|
| `subject_id` | Identifiant ABIDE `FILE_ID` | Texte, unique. Exemple : `Caltech_0051456` | Aucune. Un sujet sans `FILE_ID` (`no_filename`) est exclu et n'apparaît pas ici. |
| `site` | Site d'acquisition (`SITE_ID`) | 18 sites : CALTECH, KKI, LEUVEN_1, LEUVEN_2, MAX_MUN, NYU, OLIN, PITT, SBL, SDSU, STANFORD, TRINITY, UCLA_1, UCLA_2, UM_1, UM_2, USM, YALE | Aucune. CMU et OHSU ont été exclus en entier (voir le rapport). |
| `label` | Diagnostic, cible du modèle | `1` = TSA, `0` = contrôle. Ici : 393 TSA, 463 contrôles | Aucune. Recodage : ABIDE `DX_GROUP` 1 → 1, `DX_GROUP` 2 → 0. |
| `age` | Âge à l'IRM, en années (`AGE_AT_SCAN`) | Nombre décimal, de 6,47 à 64,0 | Aucune dans ce tableau. Le code ABIDE `-9999` serait mis à vide, puis le sujet serait exclu. |
| `sex` | Sexe | `1` = femme, `0` = homme. Ici : 137 femmes, 719 hommes | Aucune dans ce tableau. Recodage : ABIDE `SEX` 1 (homme) → 0, `SEX` 2 (femme) → 1. |
| `fiq` | QI total (`FIQ`) | Nombre, de 41 à 148 quand il est connu | **62 vides.** Le code `-9999` et les cases déjà vides sont des manquants. Le sujet **reste** dans le tableau. À LEUVEN_2 le QI manque pour tout le site (32/32), à SBL pour 21/26. L'imputation se fait dans le pli d'entraînement, jamais sur tout le jeu. |
| `handedness` | Latéralité, catégorie ABIDE `HANDEDNESS_CATEGORY` | `R` (515), `L` (58), `Ambi` (12), `Mixed` (5), `L->R` (1) | **265 vides.** Le code `-9999` est mis à vide. Le sujet reste. Le score numérique `HANDEDNESS_SCORES` n'est pas utilisé : il manque pour la majorité des sujets. |
| `mean_fd` | Déplacement moyen frame à frame, en millimètres (`func_mean_fd`) | Nombre, de 0,016 à 0,200 | Aucune dans ce tableau. Un `mean_fd` vide, ou strictement supérieur à 0,2 mm, exclut le sujet avant la construction du tableau. La valeur 0,2 mm exactement serait conservée. |

## Ce qui n'est pas dans ce tableau

ADOS, ADI-R et SRS ne sont pas des colonnes, et ne doivent pas être réintroduits
comme entrées d'un modèle : ils ont servi à poser le diagnostic (`label`).
Les utiliser serait une fuite d'étiquette.

Les plis leave-site-out sont dans `folds.csv` (`subject_id`, `site`, `fold`),
pas dans `master_table.csv`. Un site = un pli, sites triés par nom, `fold`
numéroté à partir de 0.
