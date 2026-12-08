# Récupérer une évaluation fiable depuis Kaggle

Ne pas exécuter tout le Notebook : cela lancerait de nouveaux entraînements.
Ne pas relancer `train_test_split` et ne pas utiliser les offres comme CV de test.

## Cas 1 : la session originale contient encore ses variables

1. Vérifier que c’est bien la session/version ayant produit les quatre artefacts
   locaux. Les variables nécessaires sont `X_train`, `X_test`, `y_train`, `y_test`,
   `cv_nlp`, `tfidf`, `svm_optimise` (alias du meilleur estimateur, cellule 43).
   Si seul `grid_search.best_estimator_` est disponible, créer cet alias sans `.fit`.
2. Copier le contenu de `evaluation/export_kaggle.py` dans UNE cellule de cette
   session, puis appeler `export_original_session(globals())`. Aucun Notebook local
   n’est créé ou modifié. Ne pas lancer le fichier dans un processus Python séparé
   qui n’aurait pas accès aux variables : il refuserait cet export.
3. Le dossier `/kaggle/working/smarthire_models` doit contenir les quatre artefacts
   originaux. Adapter `models_dir` si leur emplacement a changé. Le script compare
   les coefficients SVM, le vocabulaire/IDF et les empreintes des fichiers ; il ne
   réécrit pas les modèles.
4. Télécharger seulement `evaluation_export/` : `test_cv.csv`, `manifest.json`,
   `train_manifest.json`, éventuellement les prédictions historiques présentes.
   Placer les fichiers dans `C:\SmartHire-AI\data\evaluation\`.
5. Le manifeste conserve l’ordre des IDs, les empreintes SHA-256 des textes train
   et des fichiers, et l’origine déclarée du split. Il permet de détecter les
   changements et recouvrements ; il ne prouve pas, à lui seul, la provenance historique.

Ces CV restent des données personnelles, même après anonymisation partielle :
conserver cet export local, exclu de Git. Ne pas le publier pour la soutenance.

## Cas 2 : seule une version Kaggle sauvegardée subsiste

Ouvrir les sorties de la version exacte et rechercher :

- `comparaison_classification.csv` (SVM optimisé/RoBERTa) ;
- `paires_annotation.csv` (à annoter réellement : la colonne `pertinent` était vide) ;
- un export du split `X_test/y_test`, des IDs et prédictions par CV ;
- le Notebook téléchargé **avec ses sorties sauvegardées**.

Un tableau agrégé peut fournir seulement les métriques qu’il contient. On ne peut
pas retrouver une matrice de confusion ni précision/rappel par classe à partir de
la seule accuracy ou du F1 global. Les prédictions par CV et vrais labels sont requis.
Si le split n’a jamais été exporté et si la mémoire de session est perdue, aucune
reconstruction historique fiable ne peut être garantie : le rapport doit le signaler.

## Matching et annotation

Utiliser de vrais CV indépendants pour l’étude. Dans le code original,
`indices_cv_eval` est choisi dans tout `cv_nlp`, donc pas nécessairement dans `X_test`.
Une catégorie professionnelle commune n’est pas une annotation de pertinence.

Pour annoter, utiliser les descriptions complètes et une grille définie à l’avance,
par exemple 0 = non pertinent, 1 = pertinent, 2 = très pertinent, puis faire juger
les paires par des personnes compétentes. Documenter consignes, annotateurs,
désaccords, date et périmètre du pool ; laisser les non-jugées manquantes.

Le format local attendu pour `qrels.csv` est `cv_id,job_id,relevance`. **Ne pas créer
ce fichier avec de fausses valeurs par défaut.**

- Tous les cinq résultats du CV doivent être annotés pour P@5/MRR@5.
- Recall@5 nécessite le nombre total des offres pertinentes. NDCG@5 nécessite
  l’idéal de référence. Le script exige les jugements exhaustifs des 14 073 offres
  de chaque CV pour ces deux métriques, afin de ne pas confondre pool et catalogue.
- Un pool Top 5 TF-IDF ∪ Top 5 MiniLM suffit à une comparaison conditionnée à ce pool,
  pas à un Recall@5 global garanti. Ne pas annoter les autres offres implicitement 0.
- Le script exporte les effectifs admissibles par métrique et ne remplace pas les
  métriques indisponibles par zéro. Les gains NDCG sont linéaires et explicités.
- Sans annotations, `--matching` produit des recommandations réelles pour revue
  qualitative, jamais des conclusions automatiques sur leur qualité.

## Commandes locales

```powershell
cd C:\SmartHire-AI
.\.venv\Scripts\python.exe -B evaluation/evaluate_models.py
.\.venv\Scripts\python.exe -B evaluation/evaluate_models.py --test-bundle data/evaluation
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
# Utiliser un dossier distinct si le précédent contient déjà des métriques :
.\.venv\Scripts\python.exe -B evaluation/evaluate_models.py --test-bundle data/evaluation --matching --output results/evaluation_matching
# Une fois les annotations humaines disponibles, ajouter :
# --qrels data/evaluation/qrels.csv
```

Aucun téléchargement ni entraînement supplémentaire n’est requis. Tous les exports
sont limités à `results/`. Les métriques de classification conservent les CV hors
vocabulaire dans l’évaluation et les signalent ; aucune sélection favorable du test.
Précision nulle en cas de classe jamais prédite : convention `zero_division=0`,
explicitement utilisée. Les 24 classes doivent toutes être présentes dans le test.
