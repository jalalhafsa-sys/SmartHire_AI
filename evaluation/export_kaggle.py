"""À exécuter dans la session Kaggle ORIGINALE, sans split ni entraînement.

Copier dans une cellule de la session active (ou exec du code avec globals()).
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import joblib


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def text_sha(value):
    return hashlib.sha256(str(value).encode('utf-8')).hexdigest()


def export_original_session(scope, models_dir='/kaggle/working/smarthire_models',
                            destination='/kaggle/working/evaluation_export'):
    required=['X_train','X_test','y_train','y_test','cv_nlp','tfidf','svm_optimise']
    missing=[n for n in required if n not in scope]
    if missing:raise ValueError('Variables originales absentes : '+', '.join(missing)+'. Ne pas recréer un split.')
    xtrain,xtest,ytrain,ytest=[scope[n] for n in ['X_train','X_test','y_train','y_test']]
    cv=scope['cv_nlp']
    if not xtrain.index.equals(ytrain.index) or not xtest.index.equals(ytest.index):
        raise ValueError('Indices texte/labels non alignés.')
    if not cv.index.is_unique or not xtrain.index.is_unique or not xtest.index.is_unique:
        raise ValueError('Indices du corpus non uniques.')
    if set(xtrain.index)&set(xtest.index):raise ValueError('Indices train/test communs.')
    for x,y in [(xtrain,ytrain),(xtest,ytest)]:
        if not x.equals(cv.loc[x.index,'texte_final']) or not y.equals(cv.loc[x.index,'Category']):
            raise ValueError('Le split ne correspond pas au corpus original.')
    train_ids=cv.loc[xtrain.index,'ID'].astype(str).tolist()
    test_ids=cv.loc[xtest.index,'ID'].astype(str).tolist()
    if len(set(test_ids))!=len(test_ids) or set(train_ids)&set(test_ids):
        raise ValueError('IDs non indépendants.')
    train_hashes=list(map(text_sha,xtrain))
    if set(train_hashes)&set(map(text_sha,xtest)):
        raise ValueError('Textes normalisés identiques entre train et test : fuite à documenter, ne pas refaire arbitrairement le split.')
    # Vérifier les objets en mémoire par rapport aux artefacts réellement livrés.
    models=Path(models_dir)
    original_tfidf=joblib.load(models/'tfidf.joblib')
    original_svm=joblib.load(models/'svm_optimise.joblib')
    if original_tfidf.vocabulary_!=scope['tfidf'].vocabulary_ or not np.array_equal(original_tfidf.idf_,scope['tfidf'].idf_):
        raise ValueError('Vectoriseur mémoire différent du fichier exporté.')
    for name in ['classes_','coef_','intercept_']:
        if not np.array_equal(getattr(original_svm,name),getattr(scope['svm_optimise'],name)):
            raise ValueError('SVM mémoire différent du fichier exporté.')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if list(destination.iterdir()):raise ValueError('Destination non vide : choisir un nouveau dossier d’export.')
    frame=pd.DataFrame({'cv_id':test_ids,'texte_final':xtest.to_numpy(),'Category':ytest.to_numpy()})
    frame.to_csv(destination/'test_cv.csv',index=False)
    (destination/'train_manifest.json').write_text(json.dumps({'cv_ids':train_ids,'text_sha256':train_hashes},indent=2),encoding='utf-8')
    artifact_names=['tfidf.joblib','svm_optimise.joblib','jobs.csv','embeddings_jobs.npy']
    manifest={'schema_version':1,'source':'original_kaggle_split','preprocessing':'kaggle_texte_final',
              'test_ids_order':test_ids,'artifacts_sha256':{n:sha(models/n) for n in artifact_names},
              'files_sha256':{n:sha(destination/n) for n in ['test_cv.csv','train_manifest.json']},
              'split_description':'Cellule 23 originale : 80/20, random_state=42, stratify=y. Split non réexécuté.',
              'train_count':len(xtrain),'test_count':len(xtest)}
    # Prédictions déjà disponibles uniquement ; jamais de nouveau modèle.
    for variable,name in [('y_pred_svm','predictions_svm_base.csv'),('y_pred_svm_opt','predictions_svm_optimise.csv')]:
        if variable in scope and len(scope[variable])==len(frame):
            pd.DataFrame({'cv_id':test_ids,'y_true':ytest.to_numpy(),'y_pred':scope[variable]}).to_csv(destination/name,index=False)
    if 'y_pred_roberta' in scope and 'id2label' in scope and len(scope['y_pred_roberta'])==len(frame):
        pd.DataFrame({'cv_id':test_ids,'y_true':ytest.to_numpy(),
                      'y_pred':[scope['id2label'][int(i)] for i in scope['y_pred_roberta']]}).to_csv(destination/'predictions_roberta.csv',index=False)
    manifest['files_sha256'].update({p.name:sha(p) for p in destination.glob('predictions_*.csv')})
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Export du split original terminé. Fichiers privés : télécharger puis placer dans data/evaluation/.')


if __name__=='__main__':
    export_original_session(globals())
