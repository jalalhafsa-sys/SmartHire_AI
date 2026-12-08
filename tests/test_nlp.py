import ast
import html
import json
import re
import unicodedata
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from app import nlp


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))
    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


class Encoder:
    tokenizer = Tokenizer()
    def encode(self, chunks, **kwargs):
        assert kwargs == dict(batch_size=16, convert_to_numpy=True, show_progress_bar=False)
        return np.array([[len(c.split()), 1, 2] for c in chunks], dtype=np.float32)


def notebook_functions():
    nb = json.loads((nlp.ROOT / "notebooks/smarthire_nlp.ipynb").read_text(encoding="utf-8"))
    names = {"anonymiser_cv", "nettoyer_texte", "normaliser_texte", "segmenter_texte", "generer_embedding_document"}
    scope = dict(np=np, re=re, html=html, unicodedata=unicodedata)
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        source = "".join(source) if isinstance(source, list) else source
        if not any("def " + name + "(" in source for name in names):
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "kaggle", "exec"), scope)
    assert names <= scope.keys()
    return scope


@pytest.mark.parametrize("text", ["<b>Python</b> &amp; SQL\nＡＢＣ", "a@example.com linkedin.com/in/test +212 612345678", "Data science " * 451])
def test_exact_kaggle_parity(text):
    original = notebook_functions()
    expected = original["normaliser_texte"](original["nettoyer_texte"](original["anonymiser_cv"](text)))
    assert nlp.preprocess(text) == expected
    model = Encoder()
    assert nlp.segmenter_texte(expected, model) == original["segmenter_texte"](expected, model)
    np.testing.assert_allclose(nlp.generer_embedding_document(expected, model), original["generer_embedding_document"](expected, model))


@pytest.mark.parametrize("count, sizes", [(1,[1]),(200,[200]),(201,[200,1]),(451,[200,200,51])])
def test_chunk_boundaries(count, sizes):
    assert [len(c.split()) for c in nlp.segmenter_texte("x " * count, Encoder())] == sizes


@pytest.mark.parametrize("text", ["", "  ", "<div></div>", "a" * 150001], ids=["empty", "spaces", "html", "too_long"])
def test_invalid_cv(text):
    with pytest.raises(ValueError):
        nlp.preprocess(text)


def test_mean_then_normalization():
    vector = nlp.generer_embedding_document("x " * 201, Encoder())
    mean = np.array([100.5,1,2])
    np.testing.assert_allclose(vector, mean / np.linalg.norm(mean), rtol=1e-6)


def test_filter_preserves_positions():
    jobs = pd.DataFrame({"title":["Python", "SQL", "Python"], "description":["a","b","c"]}, index=[10,20,30])
    result = nlp.recommend(jobs, [.2,.9,.8], "Python", .3)
    assert result.position_source.tolist() == [2]
    assert result.index.tolist() == [30]
    assert result.similarite.tolist() == [.8]
    assert nlp.recommend(jobs, [.2,.9,.8], "absent").empty
    with pytest.raises(ValueError):
        nlp.recommend(jobs, [1])


def test_real_catalog():
    jobs, embeddings = nlp.load_catalog()
    assert len(jobs) == 14073
    assert embeddings.shape == (14073,384)
    assert jobs.job_id.tolist() == pd.read_csv(nlp.ROOT / "models/jobs.csv", dtype={"job_id":str}).job_id.tolist()
    scores = nlp.cosine_similarity(embeddings[0:1], embeddings).ravel()
    top = nlp.recommend(jobs, scores)
    assert top.iloc[0].similarite == pytest.approx(1, abs=1e-5)
    assert 0 in top.position_source.values


def test_catalog_rejects_corruption():
    jobs, embeddings = nlp.load_catalog()
    with pytest.raises(ValueError):
        nlp.validate_catalog(jobs.iloc[:-1], embeddings)
    broken = embeddings.copy()
    broken[0,0] = np.nan
    with pytest.raises(ValueError):
        nlp.validate_catalog(jobs, broken)


def test_real_svm_inference():
    tfidf, svm = nlp.load_classifiers()
    vector = tfidf.transform([nlp.preprocess("Python SQL machine learning software engineer")])
    assert svm.predict(vector)[0] in svm.classes_
    assert len(svm.classes_) == 24


def test_pdf_roundtrip():
    fitz = pytest.importorskip("fitz")
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72,72), "Python engineer SQL")
        content = doc.tobytes()
    assert "Python engineer SQL" in nlp.extract_pdf(content)
    with pytest.raises(ValueError):
        nlp.extract_pdf(b"invalid pdf")
    with fitz.open() as doc:
        doc.new_page()
        with pytest.raises(ValueError, match="OCR"):
            nlp.extract_pdf(doc.tobytes())


def test_end_to_end_with_controlled_encoder():
    jobs, embeddings = nlp.load_catalog()
    tfidf, svm = nlp.load_classifiers()
    class ControlledEncoder:
        tokenizer = Tokenizer()
        def encode(self, chunks, **kwargs):
            return np.tile(embeddings[0], (len(chunks), 1))
    result = nlp.analyze("Python software engineering SQL", tfidf, svm, ControlledEncoder(), embeddings)
    assert result["category"] in svm.classes_
    assert result["scores"].shape == (14073,)
    assert len(nlp.recommend(jobs, result["scores"])) == 5
    assert isinstance(nlp.common_terms(result["clean"], jobs.iloc[0].texte_final, tfidf), list)


