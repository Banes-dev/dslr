# Feuille de Route — Personne A (Exploration & Visualisation)

**Objectif :** Valider à 100 % la partie exploration statistique et visualisation de données, identifier les features discriminantes pour le modèle, et implémenter les bonus de statistiques descriptives.

---

## Étape 0 : Tronc commun (À faire ensemble au démarrage — ~1h30)
Avant de vous séparer sur vos branches respectives, mettez en place la base commune sur `main` :
- [ ] Créer un fichier utilitaire partagé (ex. `utils.py`) à la racine (ou gérer proprement le `PYTHONPATH` / les imports relatifs).
- [ ] Écrire une fonction de lecture CSV propre (sans utiliser `pandas.describe()` ni aucune fonction statistique interdite).
- [ ] Définir comment vous isolez les colonnes numériques et comment vous gérez les valeurs manquantes (`NaN` / cellules vides).
- [ ] Définir le format d'échange des features retenues pour le modèle.

---

## Étape 1 : `describe.py` — Partie Obligatoire (~3h)
**Règle critique :** Interdiction absolue d'utiliser `count`, `mean`, `std`, `min`, `max`, `percentile`, `quantile` ou `describe` (que ce soit via NumPy, Pandas ou la lib standard `statistics`). Tout doit être codé à la main.

- [ ] **Parsing & Filtrage :**
  - Récupérer le chemin du fichier CSV passé en argument (`sys.argv[1]`).
  - Ignorer automatiquement les colonnes non numériques (ex. `Index`, `Hogwarts House`, `First Name`, `Last Name`, `Birthday`, `Best Hand`).
  - Ignorer les valeurs manquantes (`NaN`) colonne par colonne lors des calculs.
- [ ] **Calculs mathématiques manuels (par colonne) :**
  - `Count` : nombre de valeurs valides (non nulles).
  - `Mean` : $\mu = \frac{1}{N} \sum_{i=1}^{N} x_i$
  - `Std` : écart-type $\sigma = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (x_i - \mu)^2}$ *(vérifiez la cohérence avec l'écart-type échantillonnal de Pandas/NumPy)*.
  - `Min` et `Max` : par parcours manuel de la liste triée ou boucle.
  - `25%`, `50%`, `75%` : trier les valeurs valides et calculer les percentiles par interpolation linéaire.
- [ ] **Affichage :**
  - Formater la sortie en colonnes alignées, fidèle à l'exemple du sujet (`Count`, `Mean`, `Std`, `Min`, `25%`, `50%`, `75%`, `Max`).
  - Tester sur `datasets/dataset_train.csv` et `datasets/dataset_test.csv` et comparer vos résultats chiffre par chiffre avec `pandas.DataFrame.describe()`.

---

## Étape 2 : `describe.py` — Bonus (Visée 125) (~1h)
*À n'activer ou finaliser qu'une fois l'étape 1 irréprochable.*

- [ ] Ajouter les métriques supplémentaires calculées manuellement dans le même tableau :
  - `Var` (Variance) : $\sigma^2$
  - `Range` (Étendue) : $\text{Max} - \text{Min}$
  - `IQR` (Écart interquartile) : $Q_3 - Q_1$ (`75% - 25%`)
  - `Skew` (Asymétrie / Skewness) ou `Kurt` (Aplatissement / Kurtosis) pour montrer une vraie maîtrise statistique en soutenance.

---

## Étape 3 : Data Visualization (`Data_Visualization/`) (~3h à 4h)
Pour cette partie, les bibliothèques graphiques (`matplotlib`, `seaborn`) sont autorisées. Chaque script doit charger `dataset_train.csv` et afficher un graphique clair avec légende, titre et noms d'axes.

- [ ] **`Data_Visualization/histogram.py` :**
  - Superposer les distributions des notes par maison de Poudlard (4 couleurs distinctes avec transparence `alpha`) pour chaque matière.
  - **Question à résoudre pour la soutenance :** *Quel cours a une distribution homogène entre les 4 maisons ?* (Indice : observez la matière où les 4 histogrammes se chevauchent quasi à l'identique — *Care of Magical Creatures* ou *Arithmancy*, à confirmer visuellement).
- [ ] **`Data_Visualization/scatter_plot.py` :**
  - Tracer un nuage de points comparant les deux matières qui présentent la plus forte corrélation (linéaire).
  - **Question à résoudre pour la soutenance :** *Quelles sont les deux features similaires ?* (Indice : *Astronomy* et *Defense Against the Dark Arts* forment une droite quasi parfaite).
- [ ] **`Data_Visualization/pair_plot.py` :**
  - Générer une matrice de scatter plots (pair plot) croisant toutes les matières numériques, colorées par `Hogwarts House`.
  - **Question à résoudre pour la soutenance :** *Quelles features retenir pour la régression logistique ?*
    - Écarter les matières homogènes (inutiles pour séparer les maisons).
    - Écarter l'une des deux matières redondantes trouvées au scatter plot.
    - Transmettre la liste exacte des features retenues à la **Personne B**.

---

## Étape 4 : Aide aux Bonus Modèle & Préparation Soutenance (~1h30)
- [ ] Ajouter un graphique comparatif de la courbe de coût (Loss vs Epochs) entre **Batch GD**, **Mini-Batch GD** et **SGD** pour appuyer la démonstration bonus lors de l'évaluation.
- [ ] Relire le code de la **Personne B** et s'assurer de savoir expliquer la fonction sigmoïde, la log-loss et la descente de gradient.