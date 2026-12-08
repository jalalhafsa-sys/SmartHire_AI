"""Fixtures unitaires uniquement : aucun résultat de modèle inventé n'est exporté."""
import json
import numpy as np
import pandas as pd
import pytest
from evaluation.evaluate_models import (classification_metrics, ranking_metrics,
    main_confusions, notebook_audit, load_test_bundle, digest, text_hash)
from app import nlp


def test_classification_hand_computed():
    values,report,cm,norm=classification_metrics(['A','A','B','B'],['A','B','B','B'],['A','B'])
    assert values['accuracy']==.75
    assert values['precision_macro']==pytest.approx((1+2/3)/2)
    assert values['recall_macro']==.75
    assert values['f1_macro']==pytest.approx((2/3+.8)/2)
    np.testing.assert_array_equal(cm,[[1,1],[0,2]])
    np.testing.assert_allclose(norm,[[.5,.5],[0,1]])
    assert main_confusions(cm,['A','B'])[0]['count']==1
    assert report.loc['A','support']==2


def test_classification_invalid_alignment():
    with pytest.raises(ValueError):classification_metrics(['A'],[],['A'])
    with pytest.raises(ValueError):classification_metrics(['B'],['A'],['A'])


def test_ranking_full_judgments():
    ids=list('abcdef')
    judged={'a':0,'b':2,'c':0,'d':1,'e':0,'f':1}
    result=ranking_metrics(list('abcde'),judged,ids)
    assert result['precision_at_5']==.4
    assert result['recall_at_5']==pytest.approx(2/3)
    assert result['mrr_at_5']==.5
    dcg=2/np.log2(3)+1/np.log2(5)
    ideal=2+1/np.log2(3)+1/np.log2(4)
    assert result['ndcg_at_5']==pytest.approx(dcg/ideal)


def test_partial_judgments_never_zero_filled():
    result=ranking_metrics(list('abcde'),{'a':1},list('abcdef'))
    assert all(np.isnan(v) for v in result.values())
    result=ranking_metrics(list('abcde'),dict(zip('abcde',[1,0,0,0,0])),list('abcdef'))
    assert result['precision_at_5']==.2
    assert np.isnan(result['recall_at_5']) and np.isnan(result['ndcg_at_5'])
    result=ranking_metrics(list('abcde'),dict.fromkeys('abcdef',0),list('abcdef'))
    assert result['mrr_at_5']==0
    assert np.isnan(result['recall_at_5']) and np.isnan(result['ndcg_at_5'])


def test_ranking_invalid():
    with pytest.raises(ValueError):ranking_metrics(list('aaaaa'),{},list('abcdef'))
    with pytest.raises(ValueError):ranking_metrics(list('abcde'),{'a':-1},list('abcdef'))


def test_notebook_has_no_numeric_evaluation_outputs():
    audit=notebook_audit(nlp.ROOT/'notebooks/smarthire_nlp.ipynb')
    assert audit['cells_with_outputs']==[41]
    assert audit['saved_images']==0
    assert 'roberta_final' in audit['cells'][41]['text_outputs'][0]
    assert 'y_pred_svm_opt' in audit['cells'][43]['source']


def bundle(tmp_path,overlap=False):
    p=tmp_path/'bundle';p.mkdir()
    frame=pd.DataFrame({'cv_id':['test-a','test-b'],'texte_final':['test alpha','test beta'],'Category':['A','B']})
    frame.to_csv(p/'test_cv.csv',index=False)
    (p/'train_manifest.json').write_text(json.dumps({'cv_ids':['train-c'],
        'text_sha256':[text_hash('test alpha' if overlap else 'train gamma')]}))
    m={'schema_version':1,'source':'original_kaggle_split','preprocessing':'kaggle_texte_final',
       'artifacts_sha256':{},'test_ids_order':frame.cv_id.tolist(),
       'files_sha256':{n:digest(p/n) for n in ['test_cv.csv','train_manifest.json']}}
    (p/'manifest.json').write_text(json.dumps(m))
    return p


def test_bundle_integrity_and_overlap(tmp_path):
    p=bundle(tmp_path)
    frame,_=load_test_bundle(p,['A','B'],{})
    assert len(frame)==2
    with pytest.raises(ValueError,match='artefacts'):load_test_bundle(p,['A','B'],{'wrong':'hash'})
    (p/'test_cv.csv').write_text('modified')
    with pytest.raises(ValueError,match='Intégrité'):load_test_bundle(p,['A','B'],{})


def test_reject_normalized_training_overlap(tmp_path):
    with pytest.raises(ValueError,match='Fuite'):load_test_bundle(bundle(tmp_path,True),['A','B'],{})

def test_historical_comparison_rejects_changed_test(tmp_path):
    from evaluation.evaluate_models import comparison_from_saved_predictions
    p=bundle(tmp_path)
    frame=pd.read_csv(p/'test_cv.csv',dtype=str)
    path=p/'predictions_svm_base.csv'
    pd.DataFrame({'cv_id':frame.cv_id,'y_true':frame.Category,'y_pred':frame.Category}).to_csv(path,index=False)
    manifest=json.loads((p/'manifest.json').read_text());manifest['files_sha256'][path.name]=digest(path)
    (p/'manifest.json').write_text(json.dumps(manifest))
    comparison=comparison_from_saved_predictions(p,frame,frame.Category,['A','B'])
    assert len(comparison)==2
    assert (comparison.accuracy==1).all()
    predictions=pd.read_csv(path,dtype=str).iloc[::-1]
    predictions.to_csv(path,index=False)
    manifest['files_sha256'][path.name]=digest(path)
    (p/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='Comparaison interdite'):
        comparison_from_saved_predictions(p,frame,frame.Category,['A','B'])


def test_kaggle_export_refuses_absent_session(tmp_path):
    from evaluation.export_kaggle import export_original_session
    with pytest.raises(ValueError,match='Variables originales absentes'):
        export_original_session({},destination=tmp_path/'never-created')
    assert not (tmp_path/'never-created').exists()
