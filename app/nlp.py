"""Inference seule. Fonctions Kaggle originales, cellules 16–18 et 28–29."""
from pathlib import Path
import html
import re
import unicodedata
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def anonymiser_cv(texte):
    texte = str(texte)

    # Masquer les adresses email
    texte = re.sub(
        r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL]', texte
    )

    # Masquer les liens LinkedIn
    texte = re.sub(
        r'(?:https?://)?(?:www\.)?linkedin\.com/\S+',
        '[LINKEDIN]', texte, flags=re.IGNORECASE
    )

    # Masquer les numéros de téléphone courants
    texte = re.sub(
        r'(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)',
        '[TELEPHONE]', texte
    )

    return texte

def nettoyer_texte(texte):
    texte = html.unescape(str(texte))
    texte = re.sub(r"<[^>]+>", " ", texte)
    texte = re.sub(r"[\r\n\t]+", " ", texte)
    texte = re.sub(r"\s+", " ", texte)
    return texte.strip()

def normaliser_texte(texte):
    # Normalisation des caractères Unicode
    texte = unicodedata.normalize("NFKC", str(texte))

    # Uniformisation des espaces
    texte = " ".join(texte.split())

    return texte.strip()

def segmenter_texte(texte, model, max_tokens=200):
    tokenizer = model.tokenizer

    # Conversion du texte en tokens
    tokens = tokenizer.encode(
        texte,
        add_special_tokens=False
    )

    # Découpage en segments
    chunks = []

    for i in range(0, len(tokens), max_tokens):
        segment = tokens[i:i + max_tokens]

        chunks.append(
            tokenizer.decode(
                segment,
                skip_special_tokens=True
            )
        )

    return chunks

def generer_embedding_document(texte, model):
    # Découper le document en chunks
    chunks = segmenter_texte(texte, model)

    # Générer un embedding pour chaque chunk
    embeddings_chunks = model.encode(
        chunks,
        batch_size=16,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Calculer la moyenne des embeddings
    embedding_document = np.mean(embeddings_chunks, axis=0)

    # Normaliser le vecteur final
    norme = np.linalg.norm(embedding_document)

    if norme > 0:
        embedding_document = embedding_document / norme

    return embedding_document


def preprocess(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Veuillez fournir un CV contenant du texte.")
    if len(text) > 150000:
        raise ValueError("CV trop long : limite de 150 000 caractères.")
    result = normaliser_texte(nettoyer_texte(anonymiser_cv(text)))
    if not result:
        raise ValueError("Aucun texte exploitable après nettoyage.")
    return result


def extract_pdf(content):
    import fitz
    if not content or len(content) > 10 * 1024 * 1024:
        raise ValueError("PDF vide ou supérieur à 10 Mo.")
    try:
        with fitz.open(stream=content, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("PDF protégé : fournir un document déverrouillé.")
            if len(doc) > 50:
                raise ValueError("PDF limité à 50 pages.")
            text = "\n".join(page.get_text() for page in doc)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Impossible de lire ce PDF.") from exc
    if not text.strip():
        raise ValueError("Aucun texte extrait : les PDF scannés nécessitent un OCR externe.")
    return text


def load_catalog(directory=ROOT / "models"):
    directory = Path(directory)
    jobs = pd.read_csv(directory / "jobs.csv", dtype={"job_id": str})
    embeddings = np.load(directory / "embeddings_jobs.npy", allow_pickle=False)
    validate_catalog(jobs, embeddings)
    embeddings.setflags(write=False)
    return jobs, embeddings


def validate_catalog(jobs, embeddings):
    if len(jobs) != 14073 or embeddings.shape != (14073, 384):
        raise ValueError("Artefacts incompatibles : exactement 14 073 offres et embeddings (14073, 384) requis.")
    for column in ("job_id", "title", "description", "texte_final"):
        if column not in jobs or jobs[column].isna().any() or jobs[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Colonne absente ou valeurs vides : {column}.")
    if jobs.job_id.duplicated().any():
        raise ValueError("Identifiants d’offres dupliqués.")
    if not np.issubdtype(embeddings.dtype, np.floating) or not np.isfinite(embeddings).all():
        raise ValueError("Embeddings non numériques ou non finis.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError("Les embeddings exportés doivent être normalisés L2.")


def load_classifiers(directory=ROOT / "models"):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            tfidf = joblib.load(Path(directory) / "tfidf.joblib")
            svm = joblib.load(Path(directory) / "svm_optimise.joblib")
    except InconsistentVersionWarning as exc:
        raise ValueError("Version incompatible : installer scikit-learn==1.6.1 pour ces artefacts Kaggle.") from exc
    if len(svm.classes_) != 24 or svm.n_features_in_ != len(tfidf.get_feature_names_out()):
        raise ValueError("SVM / TF-IDF incompatibles ou nombre de catégories différent de 24.")
    return tfidf, svm


def load_encoder():
    from sentence_transformers import SentenceTransformer
    # Cache de poids exclusivement dans le projet. Aucun entraînement.
    return SentenceTransformer(MODEL_NAME, device="cpu", cache_folder=str(ROOT / "models" / "hf_cache"))


def analyze(text, tfidf, svm, encoder, embeddings):
    clean = preprocess(text)
    sparse = tfidf.transform([clean])
    if sparse.nnz == 0:
        raise ValueError("Aucun terme du CV reconnu par le vocabulaire SVM, classification non fiable.")
    category = str(svm.predict(sparse)[0])
    vector = generer_embedding_document(clean, encoder)
    if vector.shape != (384,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ValueError("Impossible de produire un embedding valide pour ce CV.")
    scores = cosine_similarity(vector.reshape(1, -1), embeddings).ravel()
    return {"category": category, "scores": scores, "clean": clean, "chunks": len(segmenter_texte(clean, encoder))}


def recommend(jobs, scores, query="", minimum=-1.0, top_k=5):
    scores = np.asarray(scores)
    if scores.shape != (len(jobs),) or not np.isfinite(scores).all():
        raise ValueError("Scores incompatibles avec les offres.")
    mask = np.ones(len(jobs), dtype=bool)
    if query.strip():
        mask &= (jobs.title.str.contains(query.strip(), case=False, regex=False) |
                 jobs.description.str.contains(query.strip(), case=False, regex=False)).to_numpy()
    mask &= scores >= minimum
    positions = np.flatnonzero(mask)
    positions = positions[np.argsort(-scores[positions], kind="stable")][:top_k]
    result = jobs.iloc[positions].copy()
    result["similarite"] = scores[positions]
    result["position_source"] = positions
    return result


def common_terms(clean, job_text, tfidf, limit=10):
    vectors = tfidf.transform([clean, job_text])
    weights = vectors[0].multiply(vectors[1]).toarray().ravel()
    indices = np.flatnonzero(weights > 0)
    indices = indices[np.argsort(-weights[indices], kind="stable")][:limit]
    return tfidf.get_feature_names_out()[indices].tolist()
