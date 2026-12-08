# SmartHire-AI — Classification des CV et matching sémantique CV–Offres d'emploi

Projet de Master 2 Science des Données & Intelligence Artificielle (SDIA) — ENSA El Jadida, 2026/2027

- **Réalisé par :** Hafsa JALAL
- **Encadré par :** Dr. Sanae BELFROUH

---

## 1. Présentation

SmartHire-AI est une application d'aide au recrutement basée sur le NLP. Elle propose deux parcours :

- **Espace Recruteur** : le recruteur saisit une offre (intitulé, description, compétences). L'application renvoie les **5 CV les plus proches** parmi **2 481 CV**, grâce aux embeddings sémantiques MiniLM.
- **Espace Candidat** : le candidat importe son CV (PDF, image ou texte collé). L'application prédit sa **catégorie professionnelle** (SVM, 24 catégories) et lui recommande les **5 offres les plus proches** parmi **14 073 offres**.

Les scores affichés sont des **similarités cosinus**, pas des probabilités d'embauche. L'outil est une aide à la présélection et ne remplace pas une décision humaine.

## 2. Données

| Corpus | Source (Kaggle) | Taille après prétraitement |
|---|---|---|
| CV | `snehaanbhawal/resume-dataset` | 2 481 CV, 24 catégories |
| Offres d'emploi | `rajatraj0502/linkedin-job-2023` | 14 073 offres |

## 3. Démarche (notebook `notebooks/smarthire_nlp.ipynb`)

1. **Exploration des données (EDA)** : qualité, valeurs manquantes, répartition des catégories.
2. **Prétraitement NLP** : anonymisation (emails, LinkedIn, téléphones), nettoyage HTML, normalisation Unicode (NFKC), suppression des doublons.
3. **Vectorisation** :
   - TF-IDF (10 000 dimensions) ;
   - Sentence Transformers `all-MiniLM-L6-v2` (384 dimensions), avec découpage en segments de 200 tokens, moyenne des segments et normalisation L2.
4. **Classification des CV** : SVM linéaire (LinearSVC), optimisé par GridSearchCV, puis comparé à un RoBERTa-base fine-tuné.
5. **Matching CV ↔ offres** : similarité cosinus et Top 5 (comparaison TF-IDF / MiniLM).
6. **Export des artefacts** utilisés par l'application.

## 4. Résultats de classification

Jeu de test : 497 CV (split 80/20 stratifié, `random_state=42`).

| Modèle | Accuracy | F1 macro | F1 pondéré |
|---|---|---|---|
| SVM initial | 0.7002 | 0.6643 | 0.6877 |
| **SVM optimisé** (C = 10, `class_weight="balanced"`) | **0.7103** | **0.6757** | **0.6967** |
| RoBERTa-base (fine-tuné) | 0.7103 | 0.6275 | 0.6815 |

Le **SVM optimisé** est retenu dans l'application : à accuracy égale, il obtient un meilleur F1 macro que RoBERTa et reste beaucoup plus léger. Le rapport de classification détaillé et la matrice de confusion figurent dans le notebook.

## 5. Structure du dépôt

```text
app/                  Application Streamlit
  app.py              Point d'entrée de l'interface
  nlp.py              Prétraitement, classification SVM et matching (fonctions du notebook)
  recruiter.py        Recherche offre → CV
  recruiter_ui.py     Interface de l'espace recruteur
  extraction.py       Extraction de texte PDF/image et OCR (PyMuPDF + Tesseract)
  navigation.py, components.py, catalogue.py, charts.py, styles.css
notebooks/
  smarthire_nlp.ipynb Notebook complet (EDA, prétraitement, modèles, évaluation)
models/
  tfidf.joblib        Vectoriseur TF-IDF
  svm_optimise.joblib SVM optimisé
  embeddings_cvs.npy  Embeddings MiniLM des CV (2 481 × 384)
  embeddings_jobs.npy Embeddings MiniLM des offres (14 073 × 384)
  tessdata/           Dictionnaires OCR (fra, eng)
evaluation/           Scripts d'évaluation et d'export
tests/                Tests automatisés (pytest)
data/                 Emplacement des données (non versionnées)
requirements.txt
```

**Fichiers non inclus** (trop volumineux) : `models/jobs.csv` et `models/cvs.csv`. Ils sont générés par l'étape 6.4 du notebook à partir des datasets Kaggle ci-dessus, et doivent être placés dans `models/`.
Les poids de `all-MiniLM-L6-v2` sont téléchargés automatiquement au premier lancement.

## 6. Installation et lancement

Prérequis : Python 3.10 à 3.13.

```bash
git clone https://github.com/jalalhafsa-sys/SmartHire_AI.git
cd SmartHire_AI
python -m venv .venv
# Windows : .venv\Scripts\activate    |    Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

Ouvrir ensuite http://localhost:8501.

> Les modèles ont été entraînés avec **scikit-learn 1.6.1**. Cette version est fixée dans `requirements.txt` pour pouvoir les charger.

## 7. Tests

```bash
pytest -q
```

Les tests vérifient le prétraitement, le chargement des modèles, l'extraction PDF/OCR, l'interface et la recherche recruteur. Pour inclure les tests qui chargent réellement MiniLM :

```bash
# Windows PowerShell
$env:SMARTHIRE_LIVE_MODEL_TEST="1"; pytest -q
```

## 8. Technologies

Python · scikit-learn · sentence-transformers (all-MiniLM-L6-v2) · Transformers (RoBERTa) · PyTorch · Streamlit · Plotly · PyMuPDF · Tesseract OCR · pandas · NumPy

## 9. Limites et perspectives

- Corpus principalement **anglophone** : la qualité sur des CV en français reste à valider.
- Certaines catégories proches restent confondues (par exemple CONSULTANT, BPO, AUTOMOBILE, qui ont un rappel faible).
- La pertinence du matching n'a été évaluée que de façon **exploratoire** (5 offres). Une évaluation par annotation humaine à plus grande échelle est une perspective.
- L'anonymisation ne supprime pas toutes les données personnelles (notamment les noms).
- Les recommandations sont une aide à la présélection et ne doivent pas servir de décision automatique d'embauche.
