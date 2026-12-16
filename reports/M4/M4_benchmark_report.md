# Résultats du benchmark M4

## Données et protocole

- 856 sujets répartis sur 18 sites.
- 803 variables héritées de M2 (phénotype et sMRI) et 19 900 variables rs-fMRI, soit 20 703 variables.
- Évaluation leave-one-site-out sur les plis partagés avec M2.
- Imputation et standardisation ajustées sur les seuls sujets d'entraînement de chaque pli.
- Les sélections de variables des modèles concernés sont ajustées dans le pli d'entraînement.
- 20 configurations évaluées ; les audits anti-fuite ont réussi.

## Meilleur résultat

Le meilleur candidat est une régression logistique L2 avec `C=0.005`, entraînée sur l'ensemble des variables M4.

| Mesure | Résultat |
| --- | ---: |
| AUC ROC poolée | 0.7376 |
| IC bootstrap 95 % | [0.7059, 0.7707] |
| AUC moyenne par site | 0.7403 |
| Balanced accuracy | 0.6691 |
| Sensibilité TSA | 0.6081 |
| Spécificité contrôle | 0.7300 |
| F1 TSA | 0.6314 |

## Comparaison indicative

Le meilleur score M2 précédemment enregistré est une AUC de 0.6334. Le modèle fMRI seul décrit dans la PR #1 avait une AUC de 0.735 et un IC bootstrap 95 % de [0.701, 0.770]. M4 améliore le score M2 observé, tandis que son résultat reste très proche du modèle fMRI seul ; les intervalles de confiance se chevauchent largement.

Le gagnant a été choisi à partir des mêmes scores LOSO présentés ici. Ces résultats sont exploratoires ; une validation imbriquée leave-one-site-out est nécessaire pour estimer la performance après sélection du modèle.

## Fichiers de résultats

- `results/M4/M4_hyperparameter_summary.csv` : les 20 configurations.
- `results/M4/M4_hyperparameter_best_by_algorithm.csv` : meilleur réglage de chaque algorithme.
- `results/M4/M4_hyperparameter_per_site.csv` : métriques par site.
- `results/M4/M4_best_tuned_model_metadata.json` : configuration et métriques du modèle retenu.
