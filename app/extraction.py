"""Extraction en mémoire ; OCR PyMuPDF/Tesseract local, sans service distant."""
from dataclasses import dataclass, field
from pathlib import Path
import re
import fitz

TESSDATA = Path(__file__).resolve().parents[1] / 'models' / 'tessdata'


@dataclass
class Extraction:
    text: str = field(repr=False)
    preview: bytes = field(repr=False)
    pages: int
    ocr_pages: int


def usable(text):
    return len(re.findall(r'[^\W\d_]', text, flags=re.UNICODE)) >= 20


def validate_text(text):
    if not usable(text):
        raise ValueError('Texte insuffisant : fournissez au moins 20 lettres exploitables dans le CV.')
    if len(text) > 150000:
        raise ValueError('CV trop long : limite de 150 000 caractères.')
    return text


def ocr_available():
    return all((TESSDATA / f'{lang}.traineddata').is_file() for lang in ('fra', 'eng'))


def extract(content, suffix):
    if not content:
        raise ValueError('Aucun fichier sélectionné ou fichier vide.')
    if len(content) > 10 * 1024 * 1024:
        raise ValueError('Fichier supérieur à 10 Mo.')
    suffix = suffix.lower().lstrip('.')
    if suffix not in ('pdf', 'png', 'jpg', 'jpeg'):
        raise ValueError('Format accepté : PDF, PNG, JPG ou JPEG.')
    try:
        source = fitz.open(stream=content, filetype=suffix)
        with source:
            if source.needs_pass:
                raise ValueError('PDF protégé : fournissez un document déverrouillé.')
            if len(source) > 50:
                raise ValueError('Document limité à 50 pages.')
            if source.is_pdf:
                pdf_bytes = None
            else:
                if source[0].rect.width * source[0].rect.height > 40_000_000:
                    raise ValueError('Image trop grande : maximum 40 millions de pixels.')
                pdf_bytes = source.convert_to_pdf()
            doc = fitz.open(stream=pdf_bytes, filetype='pdf') if pdf_bytes else source
            try:
                texts, ocr_pages = [], 0
                if doc[0].rect.width * doc[0].rect.height > 4_000_000:
                    raise ValueError('Dimensions de page trop grandes pour une extraction sûre.')
                scale = min(1., 650 / max(doc[0].rect.width, doc[0].rect.height))
                preview = doc[0].get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes('png')
                for page in doc:
                    if page.rect.width * page.rect.height > 4_000_000:
                        raise ValueError('Dimensions de page trop grandes pour une extraction sûre.')
                    text = page.get_text(sort=True)
                    # OCR aussi les images d'un PDF mixte, sans perdre la couche texte.
                    needs_ocr = not usable(text) or bool(page.get_images())
                    if needs_ocr:
                        if not ocr_available():
                            if not usable(text):
                                raise ValueError('OCR local indisponible : dictionnaires fra et eng manquants dans models/tessdata. Ce fichier nécessite une reconnaissance de texte.')
                        else:
                            tp = page.get_textpage_ocr(language='fra+eng', dpi=180,
                                full=not usable(text), tessdata=str(TESSDATA))
                            text = page.get_text(textpage=tp, sort=True)
                            ocr_pages += 1
                    texts.append(text)
                    if sum(map(len, texts)) > 150000:
                        raise ValueError('CV trop long : limite de 150 000 caractères.')
                text = '\n'.join(texts)
                validate_text(text)
                return Extraction(text, preview, len(doc), ocr_pages)
            finally:
                if doc is not source:
                    doc.close()
    except ValueError:
        raise
    except Exception as exc:
        # Ne pas exposer les messages natifs susceptibles de contenir des données.
        raise ValueError('Lecture ou OCR impossible : fichier endommagé ou format non reconnu. Essayez un autre fichier ou collez son texte.') from exc
