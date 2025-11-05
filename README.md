# Projet-Ete2025

## Reconnaissance faciale

Ce projet met en place un pipeline complet de reconnaissance des émotions faciales à partir d'images. Le script `finetune_with_plots.py` (et son équivalent en notebook) suit les étapes suivantes :

1. **Initialisation** : importation des bibliothèques, définition du périphérique de calcul (CPU ou GPU) et des hyperparamètres globaux (taille de batch, taux d'apprentissage, nombre d'époques). Les graines aléatoires sont fixées pour garantir la reproductibilité.
2. **Chargement des données** : la classe `FaceDataset` ouvre les fichiers `.npz`, applique les transformations de base (redimensionnement, conversion en tenseur, normalisation) et, pour l'entraînement, ajoute des augmentations (recadrage aléatoire léger, retournement horizontal, variation de couleur) afin de diversifier les exemples.
3. **Fine-tuning d'EfficientNet** : la fonction `finetune_efficientnet` crée un modèle `efficientnet_b0` pré-entraîné, gèle la majorité du backbone et n'entraîne que les derniers blocs et la tête de classification. L'optimisation se fait avec `AdamW` sur la perte d'entropie croisée. Un suivi de la loss d'entraînement et de l'accuracy de validation est conservé à chaque époque.
4. **Visualisation de l'entraînement** : `plot_history` trace les courbes de loss et d'accuracy pour identifier rapidement la convergence ou un éventuel surapprentissage. Les graphiques peuvent être sauvegardés pour documentation.
5. **Extraction des descripteurs** : `extract_feats` repasse sur toutes les images avec le modèle en mode évaluation, récupère les cartes de caractéristiques (`forward_features`), applique un pooling adaptatif et sauvegarde les vecteurs résultants, les étiquettes et les identifiants sujets dans un nouveau fichier `.npz`.
6. **Classification classique** : `classify_CV` charge les descripteurs, normalise les données (StandardScaler ou RobustScaler), réduit la dimension via PCA (95 % de variance conservée) puis entraîne un classifieur linéaire (LogisticRegression pour KDEF, RidgeClassifier sinon). La performance est évaluée avec une validation croisée stratifiée à 10 plis et illustrée par une matrice de confusion et un rapport de classification détaillé.
7. **Boucle principale** : le script orchestre automatiquement ces étapes pour chacun des jeux de données fournis (`kdef`, `jaffe`, `rafd`) en affichant les métriques et en sauvegardant les ressources nécessaires.

Ce texte résume les étapes clés pour expliquer rapidement le fonctionnement du pipeline à un encadrant ou à un collaborateur.
