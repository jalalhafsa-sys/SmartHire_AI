"""Évaluation sans entraînement. Par défaut : audit, aucune métrique supposée."""
import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import nlp

ARTIFACTS = ('tfidf.joblib', 'svm_optimise.joblib', 'jobs.csv', 'embeddings_jobs.npy')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def notebook_audit(path):
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    cells = []
    for i, cell in enumerate(nb['cells']):
        outputs = cell.get('outputs', [])
        cells.append({'cell_index_zero_based': i, 'type': cell['cell_type'],
                      'execution_count': cell.get('execution_count'),
                      'output_count': len(outputs),
                      'image_outputs': sum(any(k.startswith('image/') for k in o.get('data', {})) for o in outputs),
                      'source': ''.join(cell['source']),
                      'text_outputs': [''.join(o.get('text', o.get('data', {}).get('text/plain', []))) for o in outputs]})
    return {'sha256': digest(path), 'cells': cells,
            'cells_with_outputs': [c['cell_index_zero_based'] for c in cells if c['output_count']],
            'saved_images': sum(c['image_outputs'] for c in cells)}


def load_test_bundle(directory, classes, artifact_hashes):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('source') != 'original_kaggle_split':
        raise ValueError('Provenance du split original non attestée.')
    if manifest.get('preprocessing') != 'kaggle_texte_final':
        raise ValueError('Prétraitement non identifié : exporter texte_final depuis Kaggle.')
    if manifest.get('artifacts_sha256') != artifact_hashes:
        raise ValueError('Les artefacts locaux diffèrent de ceux du split exporté.')
    for name in ('test_cv.csv', 'train_manifest.json'):
        if manifest.get('files_sha256', {}).get(name) != digest(directory / name):
            raise ValueError('Intégrité du bundle invalide : '+name)
    frame = pd.read_csv(directory / 'test_cv.csv', dtype=str, keep_default_na=False)
    if not {'cv_id', 'texte_final', 'Category'} <= set(frame):
        raise ValueError('Colonnes attendues : cv_id, texte_final, Category.')
    if frame.empty or frame.cv_id.duplicated().any() or frame.apply(lambda c:c.str.strip().eq('').any()).any():
        raise ValueError('Échantillons vides ou identifiants dupliqués.')
    if set(frame.Category) != set(classes):
        raise ValueError('Les 24 catégories du modèle doivent être représentées dans ce split de test.')
    train = json.loads((directory / 'train_manifest.json').read_text(encoding='utf-8'))
    if not train.get('cv_ids') or not train.get('text_sha256'):
        raise ValueError('Manifeste entraînement incomplet.')
    if set(frame.cv_id) & set(train['cv_ids']):
        raise ValueError('Fuite de données : identifiants entraînement/test communs.')
    if set(frame.texte_final.map(text_hash)) & set(train['text_sha256']):
        raise ValueError('Fuite de données : textes normalisés entraînement/test identiques.')
    if manifest.get('test_ids_order') != frame.cv_id.tolist():
        raise ValueError('Ordre du test différent du manifeste.')
    return frame, manifest


def predict_svm(frame, tfidf, svm):
    # texte_final est déjà le résultat EXACT du pipeline Kaggle : ne pas le nettoyer deux fois.
    features = tfidf.transform(frame.texte_final)
    if features.shape[1] != svm.n_features_in_:
        raise ValueError('Dimensions TF-IDF incompatibles.')
    return svm.predict(features), int(np.count_nonzero(features.getnnz(axis=1) == 0))


def classification_metrics(y_true, y_pred, classes):
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError('Prédictions et labels non alignés.')
    if (set(y_true) | set(y_pred)) - set(classes):
        raise ValueError('Label inconnu.')
    report = classification_report(y_true, y_pred, labels=list(classes), output_dict=True, zero_division=0)
    values = {'accuracy': accuracy_score(y_true, y_pred)}
    for average in ('macro', 'weighted'):
        for key, short in [('precision', 'precision'), ('recall', 'recall'), ('f1-score', 'f1')]:
            values[f'{short}_{average}'] = report[average+' avg'][key]
    cm = confusion_matrix(y_true, y_pred, labels=list(classes))
    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True)!=0)
    # L'accuracy globale est déjà dans values ; ne pas la diffuser en faux support par classe.
    return values, pd.DataFrame({k:v for k,v in report.items() if isinstance(v,dict)}).T, cm, normalized


def main_confusions(cm, labels):
    rows=[]
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i,j]:
                rows.append({'real_category':labels[i], 'predicted_category':labels[j],
                             'count':int(cm[i,j]), 'fraction_of_real_class':float(cm[i,j]/cm[i].sum())})
    return sorted(rows,key=lambda x:-x['count'])[:15]


def comparison_from_saved_predictions(directory, frame, optimized_predictions, classes):
    """Accepter uniquement des prédictions historiques liées au même export par SHA."""
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    values,_,_,_=classification_metrics(frame.Category,optimized_predictions,classes)
    rows=[{'model':'SVM optimisé',**values}]
    for filename,name in [('predictions_svm_base.csv','SVM de base'),('predictions_roberta.csv','RoBERTa-base')]:
        path=directory/filename
        if not path.exists():continue
        if manifest.get('files_sha256',{}).get(filename)!=digest(path):
            raise ValueError('Prédictions historiques sans empreinte vérifiée : '+filename)
        predictions=pd.read_csv(path,dtype=str,keep_default_na=False)
        if not {'cv_id','y_true','y_pred'}<=set(predictions):
            raise ValueError('Colonnes de prédictions historiques manquantes.')
        if predictions.cv_id.tolist()!=frame.cv_id.tolist() or predictions.y_true.tolist()!=frame.Category.tolist():
            raise ValueError('Comparaison interdite : split, ordre ou vrais labels différents.')
        metrics,_,_,_=classification_metrics(predictions.y_true,predictions.y_pred,classes)
        rows.append({'model':name,**metrics})
    return pd.DataFrame(rows) if len(rows)>1 else pd.DataFrame()


def export_comparison(comparison,out):
    if comparison.empty:return
    comparison.to_csv(out/'model_comparison.csv',index=False)
    plt=plotting();fig,ax=plt.subplots(figsize=(11,6))
    comparison.set_index('model')[['accuracy','f1_macro','f1_weighted']].plot.bar(
        ax=ax,color=['#6753D9','#A593ED','#25304A'],rot=0)
    ax.set(title='Classifieurs · même split Kaggle, mêmes CV',ylim=(0,1),ylabel='Score',xlabel='')
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=300);plt.close(fig)


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    return plt


def export_classification(out, values, report, cm, normalized, classes):
    pd.DataFrame([values]).to_csv(out/'classification_metrics.csv', index=False)
    report.to_csv(out/'classification_report.csv', index_label='category')
    for name, matrix in [('confusion_matrix',cm),('confusion_matrix_normalized',normalized)]:
        pd.DataFrame(matrix,index=classes,columns=classes).to_csv(out/(name+'.csv'),index_label='real_category')
    pd.DataFrame(main_confusions(cm,classes),columns=['real_category','predicted_category','count','fraction_of_real_class']).to_csv(out/'main_confusions.csv',index=False)
    plt=plotting()
    import seaborn as sns
    for name,matrix,fmt,title in [('confusion_matrix',cm,'d','Matrice de confusion · SVM optimisé'),('confusion_matrix_normalized',normalized,'.2f','Matrice normalisée par catégorie réelle')]:
        fig,ax=plt.subplots(figsize=(19,17))
        sns.heatmap(matrix,annot=True,fmt=fmt,cmap='Purples',vmin=0,vmax=1 if fmt=='.2f' else None,
                    xticklabels=classes,yticklabels=classes,annot_kws={'size':7},ax=ax)
        ax.set(title=title,xlabel='Catégorie prédite',ylabel='Catégorie réelle')
        ax.tick_params(axis='x',rotation=70);ax.tick_params(axis='y',rotation=0)
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300);plt.close(fig)
    for name,series,title in [('classification_metrics',pd.Series(values),'Métriques SVM · split Kaggle original'),
                               ('f1_per_category',report.loc[list(classes),'f1-score'],'F1-score par catégorie · SVM')]:
        fig,ax=plt.subplots(figsize=(12,9 if len(series)>10 else 5))
        series.plot.barh(ax=ax,color='#6753D9');ax.set(xlim=(0,1.06),xlabel='Score',title=title)
        for i,v in enumerate(series):ax.text(min(v+.01,1.01),i,f'{v:.4f}',va='center',fontsize=9)
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300);plt.close(fig)


def ranking_metrics(ranked_ids, judgments, catalogue_ids):
    """Aucun jugement absent n'est assimilé à un zéro.

    P@5/MRR@5 : tous les cinq résultats doivent être jugés.
    Recall/NDCG : tous les documents du catalogue doivent être jugés.
    """
    if len(ranked_ids)!=5 or len(set(ranked_ids))!=5 or not set(ranked_ids)<=set(catalogue_ids):
        raise ValueError('Cinq offres distinctes requises.')
    if set(judgments)-set(catalogue_ids) or any(not np.isfinite(v) or v<0 for v in judgments.values()):
        raise ValueError('Jugements invalides.')
    values={k:np.nan for k in ('precision_at_5','recall_at_5','mrr_at_5','ndcg_at_5')}
    if not set(ranked_ids)<=set(judgments):return values
    gains=np.array([judgments[j] for j in ranked_ids],dtype=float)
    relevant=gains>0
    values['precision_at_5']=float(relevant.sum()/5)
    positions=np.flatnonzero(relevant)
    values['mrr_at_5']=float(1/(positions[0]+1)) if positions.size else 0.
    if set(judgments)==set(catalogue_ids):
        positives=sum(v>0 for v in judgments.values())
        if positives:values['recall_at_5']=float(relevant.sum()/positives)
        discounts=np.log2(np.arange(2,7))
        ideal=np.sort(list(judgments.values()))[::-1][:5]
        idcg=np.sum(ideal/discounts)
        if idcg>0:values['ndcg_at_5']=float(np.sum(gains/discounts)/idcg)
    return values


def evaluate_matching(frame, jobs, embeddings, encoder, qrels=None):
    if qrels is not None:
        if not {'cv_id','job_id','relevance'}<=set(qrels) or qrels.duplicated(['cv_id','job_id']).any():
            raise ValueError('Annotations attendues : cv_id, job_id, relevance ; paires uniques.')
        if not set(qrels.cv_id)<=set(frame.cv_id) or not set(qrels.job_id)<=set(jobs.job_id):
            raise ValueError('Identifiant annotation inconnu.')
        qrels=qrels.copy();qrels['relevance']=pd.to_numeric(qrels.relevance,errors='raise')
        if not np.isfinite(qrels.relevance).all() or (qrels.relevance<0).any():raise ValueError('Jugements non finis ou négatifs.')
    rows,metrics=[],[]
    for row in frame.itertuples(index=False):
        vector=nlp.generer_embedding_document(row.texte_final,encoder)
        if vector.shape!=(384,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1,atol=1e-4):
            raise ValueError('Embedding CV invalide.')
        scores=nlp.cosine_similarity(vector.reshape(1,-1),embeddings).ravel()
        top=nlp.recommend(jobs,scores)
        for rank,job in enumerate(top.itertuples(index=False),1):
            rows.append({'cv_id':row.cv_id,'rank':rank,'job_id':job.job_id,'job_title':job.title,'cosine_similarity':job.similarite,'evaluation_type':'qualitative_candidates_unreviewed'})
        if qrels is not None:
            subset=qrels[qrels.cv_id==row.cv_id]
            judgment=dict(zip(subset.job_id,subset.relevance))
            metrics.append({'cv_id':row.cv_id,**ranking_metrics(top.job_id.tolist(),judgment,jobs.job_id.tolist())})
    return pd.DataFrame(rows),pd.DataFrame(metrics)


def write_summary(out,audit,classification=None,matching=None):
    available='\n'.join('- '+p.name for p in sorted(out.iterdir()) if p.is_file() and p.name!='evaluation_summary.md')
    text='''# Évaluation scientifique SmartHire-AI

## Verdict de disponibilité

Le Notebook local contient 48 cellules ; seule la cellule 41 (indices à partir de zéro)
a une sortie : chemin d’un dossier RoBERTa sur Kaggle. Aucune valeur de performance,
aucune matrice de confusion et aucun graphique ne sont sauvegardés dans ses sorties.
Les métriques présentes dans le code ne constituent pas des résultats observés.
Le bilan Markdown de la cellule 34 mentionne 2 481 CV et des tailles mémoire :
ce ne sont pas des métriques de qualité prédictive et ces effectifs ne sont pas
vérifiables localement sans le corpus CV.

## Données, variables et protocole retrouvés

- CV : /kaggle/input/datasets/snehaanbhawal/resume-dataset/Resume/Resume.csv.
  Colonnes ID, Resume_str, Category ; df_cv → cv_valides → cv_nlp.
- Offres : /kaggle/input/datasets/rajatraj0502/linkedin-job-2023/job_postings.csv.
  jobs_valides → jobs_nlp ; export local models/jobs.csv, 14 073 lignes.
- Cellule 23 : X=cv_nlp['texte_final'], y=cv_nlp['Category'] ; X_train,
  X_test, y_train, y_test ; split 80/20, stratify=y, random_state=42.
  Ce split n’a PAS été réexécuté ou reconstitué.
- Cellule 24 : X_train_tfidf, X_test_tfidf ; TF-IDF ajusté sur X_train uniquement.
- Cellule 36 : svm_model, y_pred_svm ; accuracy, F1 macro et weighted calculés en code.
- Cellule 37 : grid_search, best_estimator_ ; CV stratifiée 5 plis sur l’entraînement,
  F1 macro, C dans [0.01, 0.1, 1, 10]. Les scores CV ne sont pas des scores de test.
- Cellule 42 : y_pred_roberta, y_true_roberta, scores_cv ; logits moyens par CV,
  accuracy_roberta, f1_macro_roberta, f1_weighted_roberta. RoBERTa utilise des segments
  de 256 tokens avec stride=32 ; cette segmentation n’est PAS celle du matching.
- Cellule 43 : y_pred_svm_opt ; comparaison SVM optimisé/RoBERTa prévue sur X_test,
  export /kaggle/working/comparaison_classification.csv, absent localement.
- Cellules 44–45 : indice_cv=0, scores_tfidf, scores_minilm, top5_tfidf, top5_minilm.
  CV de démonstration choisi dans cv_nlp, pas explicitement dans le split test.
- Cellule 46 : indices_cv_eval tirés dans TOUT cv_nlp, au plus 20 CV ; union des
  Top 5 TF-IDF/MiniLM. annotations['pertinent'] est initialisé à la chaîne vide.
  /kaggle/working/paires_annotation.csv n’est donc pas, par lui-même, un référentiel
  annoté. Il est absent localement. Aucun jugement humain sauvegardé n’est disponible.

## Classification et comparaison

''' + (classification if classification else '''**Non calculable avec les fichiers locaux actuels.** Aucun CV de test étiqueté,
aucun y_test, aucune prédiction de test ni sortie numérique du Notebook disponible.
Accuracy, précision/rappel/F1 macro et weighted, rapport 24 classes et matrices de
confusion sont indisponibles. Aucune principale confusion ne peut être identifiée.
Le code compare potentiellement les mêmes CV pour SVM et RoBERTa, mais aucun résultat
observé comparable n’est disponible : pas de tableau ou graphique chiffré créé.
''') + '''
## Matching MiniLM

''' + (matching if matching else '''**Ni métriques de pertinence ni étude qualitative sur de vrais CV de test possibles** :
aucun CV de test et aucun jugement CV–offre n’est présent localement. Aucun texte
d’offre n’a été présenté comme CV de test. Les précédentes vérifications d’inférence,
réencodage ou auto-similarité sont des tests techniques, pas Precision@5 ou Recall@5.
''') + '''
Un cosinus mesure la proximité de deux vecteurs, pas la pertinence jugée par un humain,
ni une probabilité d’embauche. P@5/MRR@5 nécessitent tous les jugements du Top 5.
Recall@5 nécessite le nombre total d’offres pertinentes ; NDCG@5 nécessite les gains
et un classement idéal justifié. Une annotation partielle n’autorise pas à traiter les
non-annotées comme négatives. Le script exige un catalogue exhaustivement jugé pour
Recall/NDCG ; ces métriques restent manquantes sinon. NDCG utilise un gain linéaire
relevance/log2(rang+1). Une requête sans pertinent a Recall et NDCG indéfinis.
Les moyennes sont calculées par métrique uniquement sur les CV admissibles, avec
leur effectif explicite ; les CV non évaluables ne sont pas remplacés par des zéros.

## Forces, limites et risques méthodologiques

- Pipeline d’inférence disponible, TF-IDF/SVM chargés ; 24 classes vérifiées.
- Catalogue de 14 073 offres et matrice (14073, 384) finie et normalisée validés,
  ordre source conservé. Ce contrôle ne prouve pas seul l’alignement historique.
- Fonctions Kaggle inchangées : anonymisation partielle, nettoyage, NFKC ; MiniLM,
  blocs de 200 tokens, moyenne des segments puis L2. Aucun entraînement effectué.
- Corpus principalement anglophone ; généralisation au français non démontrée.
- Le Notebook déduplique les CV bruts avant normalisation, mais ne supprime pas
  les doublons CV après normalisation (contrairement aux offres). Il faut donc
  vérifier les textes train/test identiques ; le script refuse cette fuite si détectée.
- Le TF-IDF a été ajusté avant GridSearchCV sur tout X_train : le vocabulaire/IDF
  connaissent les plis de validation internes. Les scores CV peuvent être optimistes ;
  cela ne prouve pas une fuite du test externe, resté séparé dans le code.
- Pas de manifeste historique de split livré avec les modèles. Un export signé par
  empreintes garantit l’intégrité après export, pas l’honnêteté de sa provenance.
- Aucun score de performance n’est inféré des hyperparamètres, des poids SVM ou de
  la similarité d’une offre avec elle-même. Aucun modèle n’est déclaré supérieur.

## Récupérer les éléments manquants

Voir evaluation/EXPORT_KAGGLE.md et evaluation/export_kaggle.py.
Exporter le split original depuis une session qui le contient encore, avec les mêmes
artefacts. Si la session est perdue, chercher ses fichiers de sortie ou sa version
Kaggle sauvegardée avec résultats ; ne pas relancer un split arbitraire ou l’entraînement.
Si rien n’a été sauvegardé, la reproduction historique exacte ne peut pas être certifiée.

## Exports effectivement disponibles

''' + available + '''

Les CSV et PNG de performance absents ne sont pas créés à vide. Aucun graphique
statistique de performance n’est produit en l’absence d’observations fiables.
Les captures UI existantes ne sont pas des figures d’évaluation scientifique.

## Reproduction Windows

```powershell
cd C:\\SmartHire-AI
.\\.venv\\Scripts\\python.exe -B evaluation/evaluate_models.py
# Après récupération du split original :
.\\.venv\\Scripts\\python.exe -B evaluation/evaluate_models.py --test-bundle data/evaluation
# Matching sur les mêmes vrais CV (maximum 20 par défaut) :
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\\.venv\\Scripts\\python.exe -B evaluation/evaluate_models.py --test-bundle data/evaluation --matching --output results/evaluation_matching
# Avec annotations humaines : ajouter --qrels data/evaluation/qrels.csv
.\\.venv\\Scripts\\python.exe -B -m pytest tests/test_evaluation.py -q -p no:cacheprovider
```

Sources méthodologiques :
[matrices scikit-learn](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.confusion_matrix.html),
[rapport scikit-learn](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.classification_report.html).
'''
    (out/'evaluation_summary.md').write_text(text,encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-bundle',type=Path)
    parser.add_argument('--matching',action='store_true')
    parser.add_argument('--matching-limit',type=int,default=20)
    parser.add_argument('--qrels',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/evaluation')
    args=parser.parse_args(argv)
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results'):
        parser.error('Les exports doivent rester dans results/ du projet.')
    if args.matching_limit<1 or args.qrels and not args.matching or args.matching and not args.test_bundle:
        parser.error('Matching : bundle requis, limite positive ; qrels nécessite --matching.')
    free=shutil.disk_usage(ROOT).free
    if free<200*1024**2:raise ValueError('Moins de 200 Mo libres : espace insuffisant.')
    out.mkdir(parents=True,exist_ok=True)
    # Dossier dédié : éviter de mélanger deux évaluations ou de masquer des résultats périmés.
    known={'audit.json','notebook_inventory.json','evaluation_summary.md','run_manifest.json'}
    if any(p.name not in known for p in out.iterdir()):
        raise ValueError('Le dossier contient déjà des résultats : utiliser --output results/evaluation_run2 pour un nouveau calcul.')
    before={n:digest(ROOT/'models'/n) for n in ARTIFACTS}
    protected={str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'notebooks/smarthire_nlp.ipynb',*sorted((ROOT/'app').glob('*'))] if p.is_file()}
    tfidf,svm=nlp.load_classifiers()
    jobs,embeddings=nlp.load_catalog()
    inventory=notebook_audit(ROOT/'notebooks/smarthire_nlp.ipynb')
    audit={'disk_free_bytes':free,'python':platform.python_version(),
           'packages':{n:metadata.version(n) for n in ['numpy','pandas','scikit-learn','sentence-transformers','torch']},
           'artifacts_sha256':before,'catalogue_rows':len(jobs),'embedding_shape':list(embeddings.shape),
           'classes':list(map(str,svm.classes_)),'tfidf_features':len(tfidf.get_feature_names_out()),
           'svm_parameters':svm.get_params(),
           'tfidf_parameters':{k:tfidf.get_params()[k] for k in ['max_features','ngram_range','min_df','sublinear_tf','lowercase','stop_words']},
           'notebook_cells_with_outputs':inventory['cells_with_outputs'],'notebook_saved_images':inventory['saved_images'],
           'test_bundle_supplied':bool(args.test_bundle),'qrels_supplied':bool(args.qrels),
           'existing_results':[{'name':p.name,'bytes':p.stat().st_size} for p in sorted((ROOT/'results').iterdir()) if p.is_file()]}
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'notebook_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    classification=matching=None
    if args.test_bundle:
        frame,manifest=load_test_bundle(args.test_bundle,svm.classes_,before)
        predicted,oov=predict_svm(frame,tfidf,svm)
        values,report,cm,normalized=classification_metrics(frame.Category,predicted,svm.classes_)
        export_classification(out,values,report,cm,normalized,svm.classes_)
        classification=f'Calcul sur {len(frame)} CV du split Kaggle exporté, {oov} vecteurs hors vocabulaire (conservés, jamais exclus).\n\n'+pd.Series(values).to_string()+'\n\nPrincipales confusions :\n'+json.dumps(main_confusions(cm,svm.classes_),ensure_ascii=False,indent=2)
        comparison=comparison_from_saved_predictions(args.test_bundle,frame,predicted,svm.classes_)
        export_comparison(comparison,out)
        classification+='\n\nComparaison : '+(comparison.to_string(index=False) if not comparison.empty else 'aucune prédiction historique vérifiée d’un second modèle disponible.')+'\n'
        if args.matching:
            qrels=pd.read_csv(args.qrels,dtype={'cv_id':str,'job_id':str}) if args.qrels else None
            if qrels is not None:
                unknown=set(qrels.cv_id)-set(frame.cv_id)
                if unknown:raise ValueError('Annotations de CV hors test.')
                selected=frame[frame.cv_id.isin(qrels.cv_id)]
                if selected.empty:raise ValueError('Aucun CV annoté du test.')
            else:selected=frame.iloc[:args.matching_limit]
            top,metrics=evaluate_matching(selected,jobs,embeddings,nlp.load_encoder(),qrels)
            top.to_csv(out/'matching_evaluation.csv',index=False)
            matching=f'{len(selected)} vrais CV de test : recommandations calculées, proposées à une revue qualitative humaine ; aucun jugement automatique de pertinence.\n'
            if not metrics.empty:
                metrics.to_csv(out/'matching_per_query.csv',index=False)
                summary=metrics.drop(columns='cv_id').agg(['mean','count']).T
                summary.to_csv(out/'matching_metrics.csv',index_label='metric')
                matching+='\nMoyennes et effectifs évaluables :\n'+summary.to_string()+'\n'
                valid=summary[summary['count']>0]['mean']
                if len(valid):
                    plt=plotting();fig,ax=plt.subplots(figsize=(10,5));valid.plot.bar(ax=ax,color='#6753D9');ax.set_ylim(0,1);fig.tight_layout();fig.savefig(out/'matching_metrics.png',dpi=300);plt.close(fig)
    assert before=={n:digest(ROOT/'models'/n) for n in ARTIFACTS},'Artefacts modifiés'
    assert all(digest(ROOT/p)==h for p,h in protected.items()),'Application ou Notebook modifié'
    run={'argv':sys.argv[1:] if argv is None else argv,'protected_files_unchanged':True,
         'artifact_hashes':before,'classification_evaluated':classification is not None,
         'matching_evaluated':matching is not None,'output':str(out)}
    (out/'run_manifest.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    write_summary(out,audit,classification,matching)
    print('Audit terminé : '+str(out/'evaluation_summary.md'))
    if classification is None:print('Métriques indisponibles : split test étiqueté et annotations absents. Aucun score inventé.')


if __name__=='__main__':
    main()
