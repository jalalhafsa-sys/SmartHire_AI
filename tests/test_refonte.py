"""Parcours de refonte : données réelles et fixtures de documents en mémoire."""
import io
import numpy as np
import pytest
import fitz
from app import nlp, extraction, catalogue, charts
from app.navigation import PAGES
from streamlit.testing.v1 import AppTest


def document():
    # Extrait réel du catalogue : document technique, pas un CV inventé.
    jobs,_=nlp.load_catalog()
    return str(jobs.iloc[0].texte_final)


def pdf_text(text):
    with fitz.open() as doc:
        page=doc.new_page()
        page.insert_textbox((40,40,550,800),text[:2600],fontsize=11)
        return doc.tobytes()


def image_bytes(text,fmt='png'):
    with fitz.open(stream=pdf_text(text),filetype='pdf') as doc:
        png=doc[0].get_pixmap(matrix=fitz.Matrix(2,2)).tobytes('png')
    if fmt=='png':
        return png
    from PIL import Image
    image=Image.open(io.BytesIO(png))
    out=io.BytesIO();image.save(out,format='JPEG')
    return out.getvalue()


def test_pdf_all_pages():
    with fitz.open() as doc:
        for text in ('Software engineer Python SQL experience','Data science statistics machine learning'):
            doc.new_page().insert_text((60,60),text)
        result=extraction.extract(doc.tobytes(),'pdf')
    assert result.pages==2 and result.ocr_pages==0
    assert 'Python' in result.text and 'statistics' in result.text
    assert result.preview.startswith(b'\x89PNG')


@pytest.mark.parametrize('fmt',['png','jpg','jpeg'])
def test_real_image_ocr(fmt):
    assert extraction.ocr_available(), 'Installer les dictionnaires OCR avant la validation complète'
    result=extraction.extract(image_bytes('Software engineer Python SQL experience\nDeveloppement logiciel formation informatique',fmt),fmt)
    assert 'Python' in result.text and 'SQL' in result.text
    assert 'logiciel' in result.text
    assert result.ocr_pages==1


def test_real_scanned_pdf():
    png=image_bytes('Software engineer Python SQL experience\nFormation informatique developpement logiciel')
    with fitz.open() as doc:
        doc.new_page().insert_image(fitz.Rect(0,0,595,842),stream=png)
        result=extraction.extract(doc.tobytes(),'pdf')
    assert 'Python' in result.text and result.ocr_pages==1


def test_ocr_unavailable_precise(monkeypatch):
    monkeypatch.setattr(extraction,'ocr_available',lambda:False)
    with pytest.raises(ValueError,match='OCR local indisponible'):
        extraction.extract(image_bytes('Software engineer Python SQL experience'),'png')


def test_extraction_errors():
    for data,ext in [(b'','pdf'),(b'broken','pdf'),(b'xx','exe')]:
        with pytest.raises(ValueError):
            extraction.extract(data,ext)
    with fitz.open() as doc:
        doc.new_page()
        with pytest.raises(ValueError,match='Texte insuffisant'):
            extraction.extract(doc.tobytes(),'pdf')
    with pytest.raises(ValueError,match='20 lettres'):
        extraction.validate_text('123 456 !')


def test_filter_pagination_order():
    jobs,_=nlp.load_catalog()
    original=jobs.job_id.tolist()
    indices=catalogue.positions(jobs)
    assert catalogue.paginate(indices,1).tolist()==list(range(10))
    assert catalogue.paginate(indices,2).tolist()==list(range(10,20))
    assert len(catalogue.paginate(indices,1408))==3
    filtered=catalogue.positions(jobs,title=str(jobs.iloc[0].title))
    assert 0 in filtered
    assert not len(catalogue.positions(jobs,keywords='NO_SUCH_KEYWORD_93874239'))
    assert original==jobs.job_id.tolist()


def test_plotly_real_values():
    jobs,embeddings=nlp.load_catalog()
    scores=nlp.cosine_similarity(embeddings[0:1],embeddings).ravel()
    top=nlp.recommend(jobs,scores).assign(Offre=lambda x:x.title)
    fig=charts.bar(top,'similarite','Offre','Top 5',True)
    np.testing.assert_allclose(fig.data[0].x,top.similarite)
    assert list(fig.layout.xaxis.range)==[-1,1]


def app():
    at=AppTest.from_file(str(nlp.ROOT/'app/app.py')).run(timeout=60)
    assert not at.exception and not at.error
    return at


def nav(at,page):
    at.sidebar.radio[0].set_value(page).run(timeout=60)
    assert not at.exception, str(at.exception)
    return at


def test_four_pages_and_empty_states():
    at=app()
    assert at.title[0].value=='Bienvenue sur SmartHire-AI'
    for page in PAGES:
        nav(at,page)
        assert not at.error
    nav(at,'Analytics')
    assert len(at.get('plotly_chart'))==1
    nav(at,'Analyse de CV')
    assert [t.label for t in at.tabs]==['Importer un fichier','Coller le texte']
    assert next(b for b in at.button if b.key=='analyze_file').disabled
    next(b for b in at.button if b.key=='analyze_text').click().run()
    assert any('20 lettres' in e.value for e in at.error)


def test_removed_page_returns_to_home():
    at=AppTest.from_file(str(nlp.ROOT/'app/app.py'))
    at.session_state['navigation']='Classification NLP'
    at.run(timeout=60)
    assert not at.exception
    assert at.title[0].value=='Bienvenue sur SmartHire-AI'
    assert PAGES==['Dashboard','Analyse de CV','Espace Recruteur','Analytics']


@pytest.mark.skipif(__import__('os').environ.get('SMARTHIRE_LIVE_MODEL_TEST')!='1',reason='MiniLM local : activer SMARTHIRE_LIVE_MODEL_TEST=1')
def test_live_svm_minilm_navigation_and_filters():
    at=nav(app(),'Analyse de CV')
    at.text_area[0].set_value(document())
    next(b for b in at.button if b.key=='analyze_text').click().run(timeout=180)
    assert not at.exception and not at.error
    result=at.session_state['analysis'][2]
    assert result['scores'].shape==(14073,)
    assert result['category'] in nlp.load_classifiers()[1].classes_
    assert len(at.metric)==5
    assert len(at.get('plotly_chart'))==1
    scores=result['scores'].copy()
    for page in PAGES:
        nav(at,page)
        assert not at.error
        np.testing.assert_array_equal(scores,at.session_state['analysis'][2]['scores'])
    nav(at,'Analytics')
    assert len(at.get('plotly_chart'))==2
    nav(at,'Analyse de CV')
    assert len(at.metric)==5
    at.text_input(key='match_query').set_value('NO_SUCH_KEYWORD_93874239').run()
    assert any('Aucune offre' in e.value for e in at.info)
    next(b for b in at.button if b.label=='Réinitialiser l’analyse').click().run()
    assert not at.exception
    assert 'analysis' not in at.session_state
    nav(at,'Analyse de CV')
    assert at.text_area[0].value==''

@pytest.mark.skipif(__import__('os').environ.get('SMARTHIRE_LIVE_MODEL_TEST')!='1',reason='Nécessite les poids locaux')
@pytest.mark.parametrize('kind',['pdf','png','scan'])
def test_file_import_ui_real_pipeline(monkeypatch,kind):
    import streamlit as st
    text=document()
    if kind=='pdf':
        content=pdf_text(text)
    elif kind=='png':
        content=image_bytes(text)
    else:
        with fitz.open() as doc:
            doc.new_page().insert_image(fitz.Rect(0,0,595,842),stream=image_bytes(text))
            content=doc.tobytes()
    class Upload:
        name='document-test.'+('pdf' if kind=='scan' else kind)
        type='application/pdf' if kind!='png' else 'image/png'
        def getvalue(self):
            return content
    # AppTest ne pilote pas le drag-and-drop : seule la frontière du widget est remplacée.
    # Extraction, OCR, SVM, MiniLM et affichage sont réels.
    monkeypatch.setattr(st,'file_uploader',lambda *a,**kw:Upload())
    at=nav(app(),'Analyse de CV')
    assert not at.error
    assert at.session_state['extracted'].text.strip()
    if kind!='pdf':
        assert at.session_state['extracted'].ocr_pages==1
    at.text_area[0].set_value('!')  # Ne doit jamais être mélangé au fichier.
    next(b for b in at.button if b.key=='analyze_file').click().run(timeout=180)
    assert not at.exception and not at.error
    assert len(at.metric)==5
    assert at.session_state['analysis_source']=='Fichier importé'
    next(b for b in at.button if b.key=='analyze_text').click().run()
    assert at.error
    assert 'analysis' not in at.session_state

def test_matching_view_exact_engine_parity():
    jobs,e=nlp.load_catalog()
    scores=nlp.cosine_similarity(e[0:1],e).ravel()
    for title,words,minimum in [('', '', -1.),('', 'Insurance', .2),('Agent','insurance',.1),('absent938742','',-1.)]:
        reference=nlp.recommend(jobs,scores,words,minimum,top_k=len(jobs))
        indices=catalogue.positions(jobs,title,words)
        reference=reference[reference.position_source.isin(indices)].head(5)
        actual=catalogue.matching_view(jobs,scores,title,words,minimum)
        assert reference.position_source.tolist()==actual.position_source.tolist()
        np.testing.assert_array_equal(reference.similarite,actual.similarite)
