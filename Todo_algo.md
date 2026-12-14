# Feuille de Route — Personne B (Régression Logistique & Optimisation)

**Objectif :** Implémenter un classifieur multi-classe One-vs-All atteignant **au moins 98 % d'accuracy** sur `dataset_test.csv`, et intégrer les algorithmes d'optimisation bonus (SGD et Mini-Batch GD) pour sécuriser le 125.

---

## Étape 0 : Tronc commun (À faire ensemble au démarrage — ~1h30)
Avant de vous séparer sur vos branches respectives, mettez en place la base commune sur `main` :
- [ ] Créer le module utilitaire partagé (`utils.py`) pour charger les CSV sans fonctions interdites.
- [ ] S'accorder sur la gestion des imports entre dossiers (`Logistic_Regression/` vers la racine).
- [ ] Définir la stratégie de traitement des `NaN` dans les features (ex. imputation par la moyenne ou la médiane calculée sur `dataset_train.csv` uniquement — **ne jamais supprimer de lignes dans `dataset_test.csv`** sinon l'indexation de `houses.csv` sera décalée !).

---

## Étape 1 : Prétraitement & Mathématiques de base (~3h)
- [ ] **Sélection des features :** Récupérer la liste des colonnes retenues par la **Personne A** après son analyse du `pair_plot.py`.
- [ ] **Standardisation (Z-score) :**
  - Calculer $\mu$ et $\sigma$ manuellement sur `dataset_train.csv` pour chaque feature retenue.
  - Transformer les données : $x_{\text{norm}} = \frac{x - \mu}{\sigma}$.
  - **Important :** Sauvegarder ces $\mu$ et $\sigma$ avec les poids du modèle pour appliquer exactement la même normalisation dans `logreg_predict.py`.
- [ ] **Briques mathématiques (NumPy autorisé pour le calcul matriciel) :**
  - Ajouter la colonne de biais ($x_0 = 1$) à la matrice $X$.
  - Implémenter la fonction sigmoïde : $g(z) = \frac{1}{1 + e^{-z}}$ (avec protection contre l'overflow via `np.clip`).
  - Implémenter la fonction de coût (Log-Loss) :
    $$J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(h_\theta(x^{(i)})) + (1 - y^{(i)}) \log(1 - h_\theta(x^{(i)})) \right]$$

---

## Étape 2 : Entraînement Mandatory — Batch Gradient Descent (~4h)
- [ ] **`Logistic_Regression/logreg_train.py` :**
  - Prendre `dataset_train.csv` en argument (`sys.argv[1]`).
  - Implémenter la stratégie **One-vs-All** : entraîner 4 classifieurs binaires indépendants (`Gryffindor`, `Hufflepuff`, `Ravenclaw`, `Slytherin`), où $y = 1$ pour la maison cible et $y = 0$ pour les trois autres.
  - Mettre à jour les poids par **Batch Gradient Descent** :
    $$\theta := \theta - \alpha \frac{1}{m} X^T (g(X\theta) - y)$$
  - Exporter dans un fichier de poids (ex. `weights.json` ou `weights.csv`) :
    - Les 4 vecteurs de poids $\theta$.
    - Les moyennes $\mu$ et écarts-types $\sigma$ de normalisation.
    - La liste ordonnée des features utilisées.

---

## Étape 3 : Prédiction & Validation des 98 % (~2h)
- [ ] **`Logistic_Regression/logreg_predict.py` :**
  - Prendre `dataset_test.csv` et le fichier de poids en arguments (`sys.argv[1]`, `sys.argv[2]`).
  - Remplacer les éventuels `NaN` de `dataset_test.csv` par les moyennes $\mu$ sauvegardées, puis normaliser.
  - Pour chaque élève, calculer la probabilité $h_\theta(x)$ pour chacune des 4 maisons et sélectionner la maison ayant la probabilité maximale (`argmax`).
  - Générer le fichier `houses.csv` au format strict imposé :
    ```csv
    Index,Hogwarts House
    0,Gryffindor
    1,Hufflepuff
    ...
    ```
- [ ] **Vérification de performance :**
  - Tester le modèle en cross-validation sur `dataset_train.csv` (split 80/20) avec `sklearn.metrics.accuracy_score` pour vérifier que vous dépassez largement les **98 %** requis.

---

## Étape 4 : Bonus d'Optimisation dans `logreg_train.py` (Visée 125) (~2h30)
*À intégrer proprement via des arguments CLI (ex. `argparse`) tout en gardant le Batch GD comme comportement par défaut.*

- [ ] **Bonus 1 — Stochastic Gradient Descent (SGD) (`--gd sgd`) :**
  - Mélanger aléatoirement (`shuffle`) les données à chaque epoch.
  - Mettre à jour les poids $\theta$ après **chaque échantillon** individuel ($m = 1$).
  - Ajuster le learning rate $\alpha$ (plus petit qu'en Batch GD, ex. `0.001` à `0.01`) pour garantir la convergence à > 98 %.
- [ ] **Bonus 2 — Mini-Batch Gradient Descent (`--gd mini-batch --batch-size 32`) :**
  - Mélanger les données à chaque epoch et découper le dataset en paquets de taille `batch_size`.
  - Mettre à jour les poids $\theta$ sur chaque mini-batch.
- [ ] **Option bonus pratique :** Ajouter un flag `--plot` (optionnel) qui enregistre ou affiche l'évolution de la fonction de coût pour prouver visuellement la convergence de vos 3 algorithmes en soutenance.

---

## Étape 5 : Revue croisée & Soutenance (~1h)
- [ ] Vérifier qu'aucun fichier parasite n'est suivi par Git et que les commandes du sujet fonctionnent depuis la racine sans erreur de chemin.
- [ ] Relire `describe.py` et les scripts de visualisation de la **Personne A** pour maîtriser 100 % du dépôt devant le correcteur.