# Réponses aux questions du TP9

Benchmark : `benchmark/benchmark.R`, validation croisée à 5 blocs, 2 jeux de données
(`sonar` : 2 classes, 208 lignes, 60 variables ; `wine` : 3 classes, 178 lignes, 13 variables),
4 algorithmes. Figure : `benchmark/benchmark.png`.

Taux d'erreur moyen (sur les 5 blocs de test) :

| données | CBA | featureless | cv_glmnet | plus proches voisins |
|---|---|---|---|---|
| sonar | 0.255 | 0.467 | 0.260 | 0.125 |
| wine | 0.062 | 0.600 | 0.023 | 0.051 |

## Est-ce que votre algorithme apprend quelque chose de non-trivial dans les deux jeux de données ?

Oui. Dans les deux cas, CBA fait beaucoup mieux que featureless, qui prédit toujours la classe
majoritaire : environ 25 % d'erreur contre 47 % sur sonar, et environ 6 % contre 60 % sur wine.
Sur la figure, aucun point de CBA ne se superpose à ceux de featureless. Les règles d'association
trouvent donc une vraie structure dans les données.

## Est-ce que votre algorithme est aussi bon que le modèle linéaire et les plus proches voisins ?

Pas tout à fait, même si l'écart est parfois faible.

- Sur **sonar**, CBA est à peu près au niveau du modèle linéaire (0.255 contre 0.260), mais les
  plus proches voisins font nettement mieux (0.125). Une explication possible : sonar a
  60 variables continues assez corrélées, et la discrétisation faite par CBA perd une partie de
  l'information.
- Sur **wine**, CBA (0.062) est un peu moins bon que les plus proches voisins (0.051) et que
  cv_glmnet (0.023). Avec seulement 178 lignes, les points des différents blocs se chevauchent
  beaucoup, donc la différence avec les plus proches voisins n'est pas vraiment significative.

En résumé, CBA est compétitif sans être le meilleur. Son principal intérêt est surtout
l'interprétabilité : le modèle est une courte liste de règles « si … alors classe ». On a gardé
les hyper-paramètres par défaut (`supp = 0.1`, `conf = 0.5`) ; les régler avec un `auto_tuner`
améliorerait sûrement un peu les résultats.
