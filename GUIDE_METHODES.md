# Guide pour développer une méthode

But : prévoir le SOFR effectif en J avec l'information connue à 16h30 (New York) le jour J.
Le SOFR est publié au pb près. La cible de modélisation est `y_bp = SOFR(J) - ancre`, ancre = SOFR(J-1) + variation de l'IORB en vigueur en J.
Référence à battre : `policy_anchor` (prévoir 0) — VALID 0,780 pb, TEST 2,116 pb de MAE. La persistance fait 1,567 et 2,320.

## Fichiers à produire (et seulement ceux-là)
- `sofr_lab/methods/<nom>.py` : classes héritant de `evaluation.Method`, terminées par `METHODS = [...]`. Le site les exécutera en production : `fit` puis `predict`, sans notebook, sans fichier annexe, `fit` < 60 s sur un petit serveur.
- `notebooks/<NN>_<nom>.ipynb` : notebook en français, exécuté, avec sorties et graphiques.
- `results/<nom_methode>.csv/.json` : écrits par `evaluate(...)`, jamais à la main.
- Brouillons : hors du projet. Ne modifie aucun autre fichier du projet (panel, evaluation, autres méthodes).

## Règles d'honnêteté
1. Tous les choix (variables, hyperparamètres, transformations, variante retenue) se font sur VALID ou avant, jamais en regardant TEST ou FRESH. TEST et FRESH sont calculés UNE fois, à la fin, pour les variantes finales (1 à 3 maximum).
2. Utilise `load_panel()`, `FEATURES` / `FEATURE_GROUPS`, `walk_forward`, `evaluate`. Pas de découpage aléatoire. Imputation, normalisation, sélection : ajustées dans `fit` uniquement.
3. Interdit : `sofr`, `y_bp`, `sofr_change_bp`, `anchor` comme variables contemporaines. `history` donne le passé avec la cible.
4. Un mauvais résultat est un résultat : rapporte-le tel quel. Pas de chiffre inventé ni de survente.
5. Donne si possible un intervalle à 80 % (`lo_bp`, `hi_bp`), calibré avec des résidus hors échantillon du passé seulement.

## Pistes utiles
- Les régimes changent beaucoup : 2018-2019 (réserves en baisse, pic du 17/09/2019 à +282 pb), 2020-2021 (taux ~0), 2022-2024 (réserves abondantes, SOFR quasi immobile), 2025-2026 (réserves rares, volatilité plus forte). Pense à : perte robuste (L1/Huber), cible bornée à l'entraînement, pondération des données récentes, fenêtre glissante, échelle adaptative (diviser par la volatilité récente), réduction vers 0 (shrinkage).
- Variables fortes a priori : fin de mois/trimestre, règlements du Trésor, retour à la moyenne après un saut, écart SOFR-IORB, percentiles, volume.
- La MAE récompense la médiane. L'arrondi au pb peut aider (à décider sur VALID).

## Notebook (structure)
1. Idée et pourquoi elle pourrait marcher ici. 2. Données et variables. 3. Réglages sur VALID (tableau des essais). 4. Évaluation finale via `evaluate`. 5. Graphiques : prévision/réalisé, erreurs cumulées contre la référence, erreurs selon le calendrier. 6. Interprétation. 7. Forces, limites, verdict.
Le notebook importe la méthode depuis `sofr_lab.methods.<nom>` (pas de copie du code) et doit se relancer de haut en bas : `jupyter nbconvert --to notebook --execute --inplace`. Première cellule de code : `import sys; sys.path.insert(0, "..")`. Durée d'exécution < 8 min : pour les recherches longues, lance-les en script dans ton brouillon et n'en garde dans le notebook qu'une version réduite clairement signalée, avec le tableau complet des essais.
Style : français simple, phrases courtes, titres clairs, graphiques sobres avec axes en pb. Pas d'emoji.

## Machine partagée
2 cœurs pour plusieurs agents : `n_jobs=1`, `OMP_NUM_THREADS=1`, recherches parcimonieuses (≤ 40 configurations, `refit_every` large pendant la recherche). Commandes longues : au premier plan, moins de 10 min chacune.
