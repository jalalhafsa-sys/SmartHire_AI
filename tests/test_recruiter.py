"""Matching recruteur réel et non-régression ; aucune métrique de pertinence inventée."""
import os
import numpy as np
import pandas as pd
import pytest
from app import nlp,recruiter
from streamlit.testing.v1 import AppTest


def test_actual_cv_catalog():
    cvs,vectors=recruiter.load_cvs()
    original=pd.read_csv(nlp.ROOT/'models/cvs.csv',dtype=str,keep_default_na=False)
    assert cvs.columns.tolist()==['cv_id','category','texte_final']
    assert len(cvs)==2481 and vectors.shape==(2481,384)
    assert cvs.cv_id.tolist()==original.cv_id.tolist()
    assert not vectors.flags.writeable
    assert set(cvs.category)==set(nlp.load_classifiers()[1].classes_)


def test_cv_catalog_rejects_corruption():
    cvs,e=recruiter.load_cvs()
    with pytest.raises(ValueError):recruiter.validate_cvs(cvs,e[:-1])
    broken=e.copy();broken[0,0]=np.nan
    with pytest.raises(ValueError):recruiter.validate_cvs(cvs,broken)
    broken=e.copy();broken[0]*=2
    with pytest.raises(ValueError):recruiter.validate_cvs(cvs,broken)
    broken=cvs.copy();broken.loc[1,'cv_id']=broken.loc[0,'cv_id']
    with pytest.raises(ValueError):recruiter.validate_cvs(broken,e)


def test_offer_preprocessing_and_validation():
    text=recruiter.build_offer('Software engineer','<p>Python SQL</p> a@example.com','Machine learning')
    assert text==nlp.preprocess('Software engineer <p>Python SQL</p> a@example.com Machine learning')
    for args in [('', 'Python software engineering',''),('Engineer','',''),('a','b','')]:
        with pytest.raises(ValueError):recruiter.build_offer(*args)
    with pytest.raises(ValueError):recruiter.build_offer('Engineer','a'*150001,'')


def test_privacy_by_construction():
    text='John Smith, Jane Doe, jane@example.org, +212 612345678, 123 Main Street, London. Python SQL accounting recruiting'
    assert recruiter.professional_preview(text)==['Python','SQL','Comptabilité','Recrutement']
    cvs=pd.DataFrame({'cv_id':['PERSONAL-ID'],'category':['ACCOUNTANT'],'texte_final':[text]})
    cards=recruiter.safe_cards(cvs,{'positions':np.array([0]),'scores':np.array([.5])})
    assert set(cards[0])=={'rank','alias','category','score','terms'}
    rendered=str(cards)
    for secret in ['John','Jane','example','212','Main Street','London','PERSONAL-ID']:
        assert secret not in rendered
    assert cards[0]['category']=='Comptabilité'


def recruiter_app():
    at=AppTest.from_file(str(nlp.ROOT/'app/app.py'))
    at.session_state['navigation']='Espace Recruteur'
    at.run(timeout=60)
    assert not at.exception and not at.error
    return at


def test_recruiter_empty_error():
    at=recruiter_app()
    next(b for b in at.button if b.label=='Rechercher les CV pertinents').click().run()
    assert not at.exception
    assert any('intitulé' in e.value for e in at.error)
    assert 'recruiter_result' not in at.session_state


@pytest.mark.skipif(os.environ.get('SMARTHIRE_LIVE_MODEL_TEST')!='1',reason='Poids MiniLM réels requis')
def test_live_recruiter_three_professions_and_candidate():
    jobs,_=nlp.load_catalog()
    cvs,vectors=recruiter.load_cvs()
    encoder=nlp.load_encoder()
    at=recruiter_app()
    tops=[]
    for profession in ['software engineer','accountant','teacher']:
        selected=jobs[jobs.title.str.contains(profession,case=False,regex=False)]
        assert len(selected),profession
        job=selected.iloc[0]
        at.text_input(key='recruiter_title').set_value(str(job.title))
        at.text_area(key='recruiter_description').set_value(str(job.description))
        at.text_area(key='recruiter_skills').set_value('')
        next(b for b in at.button if b.label=='Rechercher les CV pertinents').click().run(timeout=180)
        assert not at.exception and not at.error
        stamp,result=at.session_state['recruiter_result']
        assert result['scores'].shape==(2481,)
        assert len(at.metric)==5
        positions=result['positions']
        assert np.all(np.diff(result['scores'][positions])<=0)
        # Calcul indépendant sur les embeddings réels, sans réencoder le corpus.
        clean=recruiter.build_offer(str(job.title),str(job.description),'')
        v=nlp.generer_embedding_document(clean,encoder)
        expected=nlp.cosine_similarity(v.reshape(1,-1),vectors).ravel()
        np.testing.assert_allclose(result['scores'],expected,atol=1e-6)
        np.testing.assert_array_equal(positions,np.argsort(-expected,kind='stable')[:5])
        tops.append(tuple(map(int,positions)))
    assert len(set(tops))==3
    saved=at.session_state['recruiter_result'][1]['scores'].copy()
    # Vérification du parcours candidat conservé sur une vraie entrée de CV.
    at.sidebar.radio[0].set_value('Analyse de CV').run(timeout=60)
    at.text_area(key='cv_text').set_value(cvs.iloc[0].texte_final)
    next(b for b in at.button if b.key=='analyze_text').click().run(timeout=180)
    assert not at.exception and not at.error
    assert at.session_state['analysis'][2]['scores'].shape==(14073,)
    assert len(at.metric)==5
    assert at.session_state['analysis'][2]['category'] in nlp.load_classifiers()[1].classes_
    at.sidebar.radio[0].set_value('Espace Recruteur').run(timeout=60)
    assert not at.exception
    np.testing.assert_array_equal(saved,at.session_state['recruiter_result'][1]['scores'])
    assert at.text_input(key='recruiter_title').value
    assert len(at.metric)==5
    # Une saisie manuelle hors catalogue est aussi acceptée.
    at.text_input(key='recruiter_title').set_value('Ingénieur en automatisation documentaire')
    at.text_area(key='recruiter_description').set_value('Concevoir des outils Python et SQL pour automatiser le traitement documentaire, tester les applications et maintenir les pipelines.')
    at.text_area(key='recruiter_skills').set_value('Python SQL tests logiciels')
    next(b for b in at.button if b.label=='Rechercher les CV pertinents').click().run(timeout=180)
    assert not at.exception and not at.error and len(at.metric)==5
    # Une recherche invalide ne doit pas afficher les anciens résultats.
    at.text_input(key='recruiter_title').set_value('')
    next(b for b in at.button if b.label=='Rechercher les CV pertinents').click().run()
    assert at.error and 'recruiter_result' not in at.session_state
    assert 'analysis' in at.session_state
    next(b for b in at.button if b.label=='Réinitialiser l’analyse').click().run()
    assert not at.exception and 'analysis' not in at.session_state
