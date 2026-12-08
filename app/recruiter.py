"""Matching offre → CV. Aucun entraînement ; aucun texte libre de CV exposé à l'UI."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from app import nlp

CATEGORY_LABELS = {
 'ACCOUNTANT':'Comptabilité','ADVOCATE':'Droit','AGRICULTURE':'Agriculture',
 'APPAREL':'Habillement','ARTS':'Arts','AUTOMOBILE':'Automobile','AVIATION':'Aviation',
 'BANKING':'Banque','BPO':'Externalisation des processus','BUSINESS-DEVELOPMENT':'Développement commercial',
 'CHEF':'Cuisine','CONSTRUCTION':'Construction','CONSULTANT':'Conseil','DESIGNER':'Design',
 'DIGITAL-MEDIA':'Médias numériques','ENGINEERING':'Ingénierie','FINANCE':'Finance',
 'FITNESS':'Activités physiques','HEALTHCARE':'Santé','HR':'Ressources humaines',
 'INFORMATION-TECHNOLOGY':'Informatique','PUBLIC-RELATIONS':'Relations publiques',
 'SALES':'Vente','TEACHER':'Enseignement'}

# Sortie strictement contrôlée : jamais de token libre issu du CV, de nom ou de coordonnées.
SKILLS = {
 'Python':r'\bpython\b','SQL':r'\bsql\b','Java':r'\bjava\b','JavaScript':r'\bjavascript\b',
 'C++':r'(?<!\w)c\+\+(?!\w)','C#':r'(?<!\w)c#(?!\w)','HTML / CSS':r'\b(?:html|css)\b',
 'Développement logiciel':r'\b(?:software development|software engineering|développement logiciel)\b',
 'Apprentissage automatique':r'\b(?:machine learning|apprentissage automatique)\b',
 'Analyse de données':r'\b(?:data analysis|data analytics|analyse de données)\b',
 'Statistiques':r'\b(?:statistics|statistiques)\b','Excel':r'\bexcel\b','Power BI':r'\bpower\s*bi\b',
 'Tableau de bord':r'\b(?:dashboard|dashboards|tableau de bord)\b',
 'PyTorch':r'\bpytorch\b','TensorFlow':r'\btensorflow\b','Docker':r'\bdocker\b',
 'Kubernetes':r'\bkubernetes\b','Linux':r'\blinux\b','Git':r'\bgit\b',
 'AWS':r'\baws\b','Azure':r'\bazure\b','Réseaux informatiques':r'\b(?:network administration|networking|réseaux informatiques)\b',
 'Cybersécurité':r'\b(?:cybersecurity|cybersécurité|information security)\b',
 'Comptabilité':r'\b(?:accounting|comptabilité)\b','Audit':r'\bauditing\b',
 'Analyse financière':r'\b(?:financial analysis|analyse financière)\b',
 'Budget':r'\b(?:budgeting|budget management|gestion budgétaire)\b',
 'Fiscalité':r'\b(?:taxation|tax preparation|fiscalité)\b','Paie':r'\b(?:payroll|gestion de paie)\b',
 'Recrutement':r'\b(?:recruitment|recruiting|recrutement)\b',
 'Ressources humaines':r'\b(?:human resources|ressources humaines)\b',
 'Formation':r'\b(?:staff training|employee training|formation professionnelle)\b',
 'Gestion de projet':r'\b(?:project management|gestion de projet)\b','Méthodes agiles':r'\b(?:agile|scrum)\b',
 'Relation client':r'\b(?:customer service|customer support|relation client)\b',
 'Vente':r'\b(?:sales|vente)\b','Négociation':r'\b(?:negotiation|négociation)\b',
 'Marketing':r'\bmarketing\b','CRM':r'\bcrm\b','Référencement web':r'\bseo\b',
 'Communication':r'\bcommunication\b','Relations publiques':r'\b(?:public relations|relations publiques)\b',
 'Enseignement':r'\b(?:teaching|enseignement)\b','Conception pédagogique':r'\b(?:curriculum development|instructional design)\b',
 'Soins infirmiers':r'\b(?:nursing|soins infirmiers)\b','Soins aux patients':r'\b(?:patient care|soins aux patients)\b',
 'Recherche clinique':r'\b(?:clinical research|recherche clinique)\b',
 'Sécurité au travail':r'\b(?:workplace safety|occupational safety|sécurité au travail)\b',
 'Conception assistée par ordinateur':r'\b(?:autocad|computer aided design|solidworks)\b',
 'Génie mécanique':r'\b(?:mechanical engineering|génie mécanique)\b',
 'Génie électrique':r'\b(?:electrical engineering|génie électrique)\b',
 'Gestion de chantier':r'\b(?:construction management|gestion de chantier)\b',
 'Gestion des stocks':r'\b(?:inventory management|gestion des stocks)\b',
 'Logistique':r'\b(?:logistics|supply chain|logistique)\b',
 'Design graphique':r'\b(?:graphic design|design graphique)\b','Photoshop':r'\bphotoshop\b',
 'Cuisine':r'\b(?:culinary|food preparation|cuisine)\b','Hygiène alimentaire':r'\b(?:food safety|haccp)\b',
 'Maintenance':r'\bmaintenance\b','Agronomie':r'\b(?:agronomy|crop management|agronomie)\b',
 'Gestion de la qualité':r'\b(?:quality assurance|quality control|gestion de la qualité)\b',
 'Droit des contrats':r'\b(?:contract law|droit des contrats)\b','Recherche juridique':r'\b(?:legal research|recherche juridique)\b',
 'Entraînement physique':r'\b(?:personal training|fitness training|entraînement physique)\b',
 'Maintenance aéronautique':r'\b(?:aircraft maintenance|aviation maintenance)\b'}


def professional_preview(text, limit=12):
    """Une liste de termes repérés, pas une extraction exhaustive ni une compétence validée."""
    return [label for label,pattern in SKILLS.items() if re.search(pattern,str(text),re.IGNORECASE)][:limit]


def load_cvs(directory=nlp.ROOT/'models'):
    directory=Path(directory)
    cvs=pd.read_csv(directory/'cvs.csv',dtype=str,keep_default_na=False)
    vectors=np.load(directory/'embeddings_cvs.npy',allow_pickle=False)
    validate_cvs(cvs,vectors)
    vectors.setflags(write=False)
    return cvs,vectors


def validate_cvs(cvs,vectors):
    if len(cvs)<5 or vectors.shape!=(len(cvs),384):
        raise ValueError('Exports CV incompatibles : une ligne de 384 dimensions par CV et au moins cinq CV sont requis.')
    for column in ['cv_id','texte_final']:
        if column not in cvs or cvs[column].isna().any() or cvs[column].astype(str).str.strip().eq('').any():
            raise ValueError('Colonne CV absente ou vide : '+column)
    if cvs.cv_id.duplicated().any():raise ValueError('Identifiants CV dupliqués.')
    if 'category' in cvs and (cvs.category.isna().any() or not set(cvs.category)<=set(CATEGORY_LABELS)):
        raise ValueError('Catégories CV absentes ou non reconnues.')
    if not np.issubdtype(vectors.dtype,np.floating) or not np.isfinite(vectors).all():
        raise ValueError('Embeddings CV non numériques ou non finis.')
    if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError('Embeddings CV non normalisés L2.')


def build_offer(title,description,skills):
    if not isinstance(title,str) or not title.strip():raise ValueError('Renseignez l’intitulé du poste.')
    if not isinstance(description,str) or not description.strip():raise ValueError('Renseignez la description de l’offre.')
    combined=' '.join(part.strip() for part in [title,description,skills] if isinstance(part,str) and part.strip())
    if len(combined)>150000:raise ValueError('Offre trop longue : maximum 150 000 caractères au total.')
    # Pipeline des CV Kaggle : anonymisation, nettoyage HTML, NFKC, espaces.
    clean=nlp.preprocess(combined)
    if len(re.findall(r'[^\W\d_]',clean))<20:raise ValueError('Décrivez le poste avec au moins 20 lettres exploitables.')
    return clean


def search_cvs(clean,encoder,vectors):
    embedding=nlp.generer_embedding_document(clean,encoder)
    if embedding.shape!=(384,) or not np.isfinite(embedding).all() or not np.isclose(np.linalg.norm(embedding),1,atol=1e-4):
        raise ValueError('Encodage de l’offre impossible.')
    scores=nlp.cosine_similarity(embedding.reshape(1,-1),vectors).ravel()
    if not np.isfinite(scores).all():raise ValueError('Similarités non finies.')
    positions=np.argsort(-scores,kind='stable')[:5]
    return {'scores':scores,'positions':positions}


def safe_cards(cvs,result):
    """La frontière UI ne reçoit ni texte_final ni cv_id ni autre donnée libre."""
    cards=[]
    for rank,position in enumerate(result['positions'],1):
        row=cvs.iloc[int(position)]
        cards.append({'rank':rank,'alias':f'Profil CV-{int(position)+1:04d}',
                      'category':CATEGORY_LABELS.get(row.get('category'),'Catégorie non disponible'),
                      'score':float(result['scores'][position]),
                      'terms':professional_preview(row.texte_final)})
    return cards
