"""Interface SmartHire-AI : inférence inchangée dans app.nlp."""
import sys
import hashlib
from pathlib import Path
from threading import Lock
import streamlit as st
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import nlp, extraction, charts, catalogue, recruiter, recruiter_ui
from app.components import heading, empty, category, job_card
from app.navigation import sidebar, go
st.set_page_config(page_title='SmartHire-AI · Votre espace carrière',page_icon='◈',layout='wide')
st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)


def signature(names):
    return tuple((n,(nlp.ROOT/'models'/n).stat().st_size,(nlp.ROOT/'models'/n).stat().st_mtime_ns) for n in names)


@st.cache_data(show_spinner='Chargement du catalogue…')
def catalog(stamp):
    return nlp.load_catalog()


@st.cache_resource(show_spinner='Vérification des CV et de leurs embeddings…')
def cv_catalog(stamp):
    # Corpus privé en mémoire serveur uniquement ; jamais de cache disque.
    return recruiter.load_cvs()


@st.cache_resource(show_spinner='Chargement du classifieur…')
def classifiers(stamp):
    return nlp.load_classifiers()


@st.cache_resource(show_spinner='Chargement de MiniLM…')
def encoder():
    return nlp.load_encoder(),Lock()


@st.cache_data(show_spinner=False)
def title_counts(stamp):
    jobs,_=catalog(stamp)
    return jobs.title.value_counts().head(12).rename_axis('Intitulé').reset_index(name='Offres')


def action(label='Analyser mon CV'):
    st.button(label,type='primary',on_click=go,args=('Analyse de CV',))


def analyze(raw,source):
    st.session_state.pop('analysis',None)
    progress=st.progress(0,text='Vérification du document…')
    try:
        extraction.validate_text(raw)
        nlp.preprocess(raw)
        progress.progress(20,text='Chargement de TF-IDF et SVM…')
        tfidf,svm=classifiers(model_stamp)
        model,lock=encoder()
        progress.progress(45,text='Classification et matching des 14 073 offres…')
        with lock:
            result=nlp.analyze(raw,tfidf,svm,model,embeddings)
        st.session_state.analysis=(data_stamp,model_stamp,result)
        st.session_state.analysis_source=source
        progress.progress(100,text='Analyse terminée')
        st.success('Votre analyse est prête. Découvrez votre catégorie et vos cinq recommandations ci-dessous.')
    except Exception as exc:
        st.error(str(exc) if isinstance(exc,ValueError) else 'Analyse interrompue : vérifiez les artefacts et les dépendances locales. Aucun document n’a été envoyé.')
    finally:
        progress.empty()


def matching(result):
    a,b=st.columns(2)
    title=a.text_input('Intitulé du poste',key='match_title')
    query=b.text_input('Mot-clé dans le titre ou la description',key='match_query')
    with st.expander('Affiner la similarité'):
        minimum=st.slider('Similarité cosinus minimale',-1.,1.,-1.,.01,key='match_min')
    top=catalogue.matching_view(jobs,result['scores'],title,query,minimum)
    st.caption('Cosinus de −1 à 1. Ces scores ne sont pas des probabilités de recrutement. Aucun seuil de pertinence n’a été validé sur des annotations humaines.')
    if top.empty:
        st.info('Aucune offre ne correspond aux filtres. Élargissez votre recherche.')
        return
    frame=top.assign(Offre=[f'{i+1:02d} · {t[:65]}' for i,t in enumerate(top.title)])
    st.plotly_chart(charts.bar(frame,'similarite','Offre','Vos cinq meilleures correspondances',True),width='stretch',key='matching_chart')
    tfidf,_=classifiers(model_stamp)
    for rank,(_,job) in enumerate(top.iterrows(),1):
        job_card(job,rank,result['clean'],tfidf)


page=sidebar()
if page=='Espace Recruteur':
    try:
        cv_stamp=signature(['cvs.csv','embeddings_cvs.npy'])
        cvs,cv_vectors=cv_catalog(cv_stamp)
    except Exception:
        st.error('Catalogue CV indisponible : vérifiez models/cvs.csv et models/embeddings_cvs.npy, leurs colonnes et leurs dimensions. Le parcours candidat reste accessible.')
        st.stop()
    recruiter_ui.render(cvs,cv_vectors,cv_stamp,encoder)
    st.stop()
try:
    data_stamp=signature(['jobs.csv','embeddings_jobs.npy'])
    model_stamp=signature(['tfidf.joblib','svm_optimise.joblib'])
    jobs,embeddings=catalog(data_stamp)
    tfidf,svm=classifiers(model_stamp)
except Exception as exc:
    st.error(f'Artefacts indisponibles : {exc}')
    st.stop()
if 'analysis' in st.session_state and st.session_state.analysis[:2] != (data_stamp,model_stamp):
    st.session_state.pop('analysis',None)
    st.warning('Les artefacts ont changé. Relancez votre analyse.')
result=st.session_state.analysis[2] if 'analysis' in st.session_state else None

if page=='Dashboard':
    heading('Bienvenue sur SmartHire-AI','Le matching sémantique au service des recruteurs et des candidats.')
    st.markdown('<div class="hero"><h2>Une offre, les profils qui lui correspondent.</h2><p>Décrivez votre besoin de recrutement : MiniLM compare votre offre aux CV disponibles et classe les cinq profils les plus proches.</p></div>',unsafe_allow_html=True)
    left,right=st.columns(2)
    left.button('Rechercher des CV',type='primary',on_click=go,args=('Espace Recruteur',),width='stretch')
    right.button('Espace Candidat · Analyser mon CV',on_click=go,args=('Analyse de CV',),width='stretch')
    try:
        dashboard_cv_stamp=signature(['cvs.csv','embeddings_cvs.npy'])
        cvs,_=cv_catalog(dashboard_cv_stamp)
        cv_count=f'{len(cvs):,}'.replace(',',' ')
    except Exception:
        cv_count='Indisponibles'
        st.warning('Les fichiers CV ne sont pas disponibles. Le parcours candidat reste accessible.')
    for col,label,value in zip(st.columns(4),['CV disponibles','Offres disponibles','Catégories professionnelles','Analyse candidat'],[cv_count,f'{len(jobs):,}'.replace(',',' '),len(svm.classes_),'Prête' if result else 'À démarrer']):
        col.metric(label,value)
    st.subheader('Parcours principal · Recruteur')
    st.markdown('<div class="workflow">'+''.join(f'<div class="step"><span>0{i}</span>{label}</div>' for i,label in enumerate(['Saisie de l’offre','Prétraitement','Encodage MiniLM','Similarité cosinus','Top 5 CV'],1))+'</div>',unsafe_allow_html=True)
    st.subheader('Parcours Candidat')
    st.write('Importez votre CV PDF ou image, ou collez son texte : classification SVM, puis recherche des cinq offres les plus proches.')
    if result:
        category(result['category'])
        st.button('Voir mes recommandations candidat',on_click=go,args=('Analyse de CV',))
    st.caption('Traitements locaux · Scores de similarité, jamais probabilités d’embauche · Aucun réentraînement')
elif page=='Analyse de CV':
    heading('Votre prochaine opportunité commence ici','Espace Candidat · Importez votre CV ou collez son texte. Vous gardez le contrôle du contenu analysé.')
    files,text_tab=st.tabs(['Importer un fichier','Coller le texte'])
    with files:
        st.caption('PDF, JPG, JPEG ou PNG · 10 Mo maximum · PDF : 50 pages maximum')
        revision=st.session_state.get('upload_revision',0)
        upload=st.file_uploader('Glissez votre CV ici',type=['pdf','jpg','jpeg','png'],key=f'cv_file_{revision}')
        extracted=None
        if upload is not None:
            content=upload.getvalue()
            digest=hashlib.sha256(content).hexdigest()
            st.caption(f'{upload.name} · {upload.type} · {len(content)/1024:.1f} Ko')
            if st.session_state.get('file_digest')!=digest:
                st.session_state.pop('extracted',None)
                st.session_state.pop('extract_error',None)
                st.session_state.file_digest=digest
                try:
                    with st.spinner('Extraction du document et OCR local si nécessaire…'):
                        st.session_state.extracted=extraction.extract(content,Path(upload.name).suffix)
                except ValueError as exc:
                    st.session_state.extract_error=str(exc)
            extracted=st.session_state.get('extracted')
            if 'extract_error' in st.session_state:
                st.error(st.session_state.extract_error)
            if extracted:
                a,b=st.columns([1,2])
                a.image(extracted.preview,caption='Aperçu de la première page',width=240)
                b.success(f'{extracted.pages} page(s) · {len(extracted.text):,} caractères · {extracted.ocr_pages} page(s) avec OCR')
                with b.expander('Vérifier le texte extrait'):
                    st.text(extracted.text)
        if st.button('Analyser mon CV',type='primary',key='analyze_file',disabled=extracted is None):
            analyze(extracted.text,'Fichier importé')
        if not extraction.ocr_available():
            st.info('OCR local indisponible : les scans et images nécessitent les dictionnaires fra et eng dans models/tessdata. Les PDF textuels restent pris en charge.')
    with text_tab:
        raw=st.text_area('Collez le texte du CV',height=260,max_chars=150000,key='cv_text',placeholder='Expériences, compétences, formation…')
        st.caption(f'{len(raw):,} / 150 000 caractères · Le texte collé est analysé indépendamment du fichier.')
        if st.button('Analyser mon CV',type='primary',key='analyze_text'):
            analyze(raw,'Texte collé')
    result=st.session_state.analysis[2] if 'analysis' in st.session_state else None
    if result:
        category(result['category'])
        st.caption('Analyse conservée pendant votre navigation, jusqu’à la réinitialisation de la session.')
        matching(result)
elif page=='Classification NLP':
    heading('Classification de votre profil','Une catégorie professionnelle issue du modèle entraîné sur Kaggle.')
    if not result:
        empty();action()
    else:
        category(result['category'])
        a,b,c=st.columns(3)
        a.metric('Catégories du modèle',len(svm.classes_))
        b.metric('Termes TF-IDF reconnus',tfidf.transform([result['clean']]).nnz)
        c.metric('Segments du document',result['chunks'])
        st.write('Le vectoriseur TF-IDF transforme votre texte ; le SVM optimisé prédit la catégorie ci-dessus. Aucun pourcentage de confiance n’est calculé.')
        st.caption('La catégorie ne restreint pas le matching : les offres ne possèdent pas de catégorie SVM dans cet export.')
        with st.expander('Les 24 catégories du classifieur'):
            st.write(' · '.join(map(str,svm.classes_)))
elif page=='Matching sémantique':
    heading('Vos correspondances sémantiques','Cinq offres classées selon leur proximité avec votre CV.')
    if not result:
        empty();action()
    else:
        matching(result)
elif page=="Offres d’emploi":
    heading('Explorez les offres','Un catalogue réel de 14 073 opportunités, à parcourir à votre rythme.')
    a,b=st.columns(2)
    title=a.text_input('Rechercher un intitulé',key='catalog_title')
    words=b.text_input('Rechercher un mot-clé',key='catalog_query')
    indices=catalogue.positions(jobs,title,words)
    current_filter=(title,words)
    if st.session_state.get('catalog_filter')!=current_filter:
        st.session_state.catalog_page=1
        st.session_state.catalog_filter=current_filter
    pages=max(1,(len(indices)+9)//10)
    if st.session_state.get('catalog_page',1)>pages:
        st.session_state.catalog_page=1
    st.caption(f'{len(indices):,} offres trouvées · 10 offres par page'.replace(',',' '))
    number=st.number_input('Page',min_value=1,max_value=pages,step=1,key='catalog_page')
    st.caption(f'Page {number} sur {pages}')
    if not len(indices):
        st.info('Aucune offre ne correspond à cette recherche.')
    for position in catalogue.paginate(indices,int(number)):
        job_card(jobs.iloc[position])
elif page=='Analytics':
    heading('Le catalogue en perspective','Des indicateurs descriptifs calculés à partir des offres disponibles.')
    a,b,c=st.columns(3)
    a.metric('Offres',f'{len(jobs):,}'.replace(',',' '))
    b.metric('Intitulés distincts',jobs.title.nunique())
    c.metric('Description médiane',f'{int(jobs.description.str.len().median()):,} car.'.replace(',',' '))
    st.plotly_chart(charts.bar(title_counts(data_stamp),'Offres','Intitulé','Les 12 intitulés les plus représentés'),width='stretch',key='titles_chart')
    st.caption('Comptage exact des intitulés du catalogue, sans regroupement automatique des métiers.')
    if result:
        category(result['category'])
        top=nlp.recommend(jobs,result['scores'])
        top=top.assign(Offre=[f'{i+1:02d} · {t[:65]}' for i,t in enumerate(top.title)])
        st.plotly_chart(charts.bar(top,'similarite','Offre','Top 5 de votre analyse · sans filtres',True),width='stretch',key='analytics_scores')
    else:
        st.info('Analysez un CV pour ajouter la comparaison des cinq similarités à cette page.')
else:
    heading('Comprendre SmartHire-AI','Un parcours transparent, du document aux recommandations.')
    st.write('Recruteur : une offre libre est comparée aux 2 481 CV. Candidat : un CV est classifié par SVM puis comparé aux 14 073 offres. Dans les deux cas, MiniLM encode uniquement la nouvelle saisie ; les embeddings du corpus sont réutilisés.')
    steps=[('01 · Extraction & confidentialité','PyMuPDF extrait les PDF textuels. Les scans et images utilisent Tesseract intégré, en français et anglais, entièrement en local. Les CV restent en mémoire de session : aucun fichier, cache partagé ou journal de texte personnel.'),('02 · Prétraitement','Fonctions originales Kaggle : masquage email, LinkedIn et téléphone, nettoyage HTML, normalisation Unicode NFKC et espaces. Ce masquage ne supprime pas toutes les données personnelles, notamment les noms.'),('03 · TF-IDF + SVM','Le vectoriseur exporté transforme le CV. Le SVM optimisé prédit une des 24 catégories professionnelles, sans réentraînement et sans probabilité artificielle.'),('04 · Sentence-BERT / MiniLM','all-MiniLM-L6-v2 encode les blocs de 200 tokens, sans chevauchement. Moyenne des embeddings de segments puis normalisation L2 du document, identiques à Kaggle. Le module Normalize natif de MiniLM reste actif.'),('05 · Cosinus & recommandations','Le vecteur du CV est comparé aux 14 073 vecteurs des offres. Les filtres sont appliqués avant le Top 5. Une similarité cosinus, entre −1 et 1, ne prédit pas une probabilité de recrutement.'),('06 · Interprétation & limites','Les termes TF-IDF partagés sont des indices lexicaux, pas une explication causale du score sémantique. Corpus principalement anglophone : qualité sur le français non garantie. Une appréciation humaine reste nécessaire.')]
    for i in range(0,len(steps),2):
        for col,(title,body) in zip(st.columns(2),steps[i:i+2]):
            with col.container(border=True, key='method_'+title[:2]):
                st.subheader(title);st.write(body)
    st.caption('Les dimensions (14073, 384) pour les offres et (2481, 384) pour les CV, la normalisation, les identifiants et les versions sont contrôlés. L’ordre original reste inchangé ; les dimensions ne prouvent pas seules l’alignement historique des exports. Les tests réencodent trois offres de référence.')
