"""Enregistrer la revue automatique textuelle du pilote et calculer P@5.

Les décisions ci-dessous proviennent de la lecture des textes par l'assistant.
Ce script les enregistre et les agrège ; il n'exécute pas un modèle de jugement.
Il ne lit jamais la colonne cosine. Aucune annotation humaine n'est modifiée.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from evaluation.quick_matching import precision_at_5

DIRECTORY = ROOT / 'results/annotation_pilote'

# Grille : 1 = adéquation professionnelle documentée ; 0 = inadéquation du
# parcours ou contradiction d'une exigence professionnelle explicite ;
# vide = adéquation plausible mais exigence décisive impossible à vérifier.
# L'absence d'un mot-clé seul ne démontre jamais l'absence d'une compétence.
# Ni rang, ni cosine, ni catégorie SVM, ni attribut protégé utilisés.
REVIEWS = [
 ('3693051510','11174187','',
  'Longue expérience médico-chirurgicale et encadrement documentés. Seul RN Diploma explicite ; bachelor infirmier, ACLS/BLS actuels et licence dans l’État du poste non vérifiables.',
  'RN / Asst. Head Nurse Practice Leader; General Med / Surg Unit; 1976 RN Diploma'),
 ('3693051510','56520872','0',
  'Bachelor infirmier et BLS documentés, mais parcours surtout bloc opératoire, case management et communication de santé ; les 3–5 ans en unité med/surg et le leadership requis en soins aigus ne sont pas étayés.',
  'RN - OR; Staff Nurse/Evening Shift Charge Nurse; Bachelor\'s Degree : Nursing'),
 ('3693051510','27182111','0',
  'Bachelor infirmier et supervision documentés, mais expérience présentée en cabinet et premiers secours ; elle ne documente pas les 3–5 ans de med/surg hospitalier ni le management en établissement de soins aigus demandés.',
  'Clinical Care Coordinator- First Aid; Clinical Supervisor / Registered Nurse; BACHELOR OF SCIENCE : NURSING'),
 ('3693051510','16356151','0',
  'Diplôme infirmier documenté ; passage med/surg/neuro explicitement de 05/1990 à 02/1992, inférieur aux trois ans requis. Parcours ultérieur en soins à domicile, endoscopie et santé au travail, sans leadership hospitalier aigu documenté.',
  'Bachelor of Arts : NURSING; hospital staff nurse on Med-Surg/Neuro Floor (5/1990 to 2/1992)'),
 ('3693051510','24219583','',
  'BSN, supervision d’unité subaiguë et soins med/surg compatibles. Durées med/surg et leadership en soins aigus non établies ; licence, BLS et ACLS portent des expirations en 2016–2017, renouvellements inconnus.',
  'Bachelor of Science : Nursing; Registered Nurse, Supervisor; BLS (exp. 07/2017), ACLS (exp. 09/2016)'),
 ('3694122049','91153752','1',
  'Recherche utilisateurs, tests d’utilisabilité, wireframes et prototypes interactifs explicitement réalisés ; formation architecture/design et certificats UX adaptés. Inscription en bachelor seulement fortement préférée dans l’offre, non éliminatoire ici.',
  'Interactive Prototypes; Low to High-Fidelity Wireframes; Usability Testing; Master of Arch and Design'),
 ('3694122049','18795567','1',
  'Master en design industriel, recherche ethnographique, produits IoT/électromécaniques, modélisation et rendu 3D documentés : correspondance directe aux missions. Le niveau senior ne suffit pas à exclure une candidature au stage.',
  'Master of Industrial Design; ethnographic observation; Internet-of-Thing (IoT); Solidworks, Rhino 3D'),
 ('3694122049','17926546','0',
  'Compétences électromécaniques, CAO et prototypage technique réelles, mais parcours de fiabilité, validation et support matériel ; pas de projet de recherche utilisateur, wireframing ou conception UX documenté pour les missions centrales du stage.',
  'Engineering Associate; product reliability, product improvement and NPD qualification; test fixtures'),
 ('3694122049','26496059','0',
  'Formation et projets centrés sur le graphisme publicitaire, retouche et identité visuelle ; impression 3D et montage électrique mentionnés, sans démarche UX/recherche utilisateur ni conception industrielle intégrée documentée.',
  'Associate of Arts Graphic Design; marketing and promotional advertisements; Proficient in 3D printing'),
 ('3694122049','18979238','0',
  'Diplôme en génie civil et réalisations graphiques scolaires décrits ; expériences techniques en voirie et nanotechnologie. Les missions UX, recherche utilisateur et prototypage interactif ne sont pas étayées par ce parcours.',
  'Bachelor of Science : Civil Engineering; posters, and 2 dimensional designs; roadway designs'),
 ('3693580717','86828820','0',
  'Conception de luminaires et AutoCAD documentés sur plusieurs années. Les diplômes explicitement présentés sont en génie mécanique, hors des trois spécialités exigées : architectural engineering, architecture ou interior design ; Revit/AGI32 non établis.',
  'Mechanical Engineering Master of Science; Mechanical Engineering Bachelor of Science; Designed Lighting fixtures'),
 ('3693580717','13998435','',
  'Bachelor/master en interior design, projets d’éclairage et AutoCAD compatibles. Impossible d’établir quatre ans comme lighting designer, ni la maîtrise de Revit et d’AGI32 ou équivalent, à partir du texte.',
  'Lighting Designer 10/1995 to 04/1997; CAD Operator/Designer 07/1997 to 07/2005; Bachelors of Fine Arts : Interior Design'),
 ('3693580717','26496059','0',
  'Parcours de graphisme et exécution électrique, avec diplôme en graphic design ; ni diplôme d’architecture/interior design ni quatre ans de conception d’éclairage pilotée ne sont documentés.',
  'GRAPHIC DESIGNER; Associate of Arts Graphic Design; Assisted with electrical installation tasks'),
 ('3693580717','10748989','',
  'Bachelor en interior architecture, AutoCAD et projets d’éclairage hospitalier/stade documentés. Poste Lighting Designer limité à 12/2013–11/2014 ; contribution lumière du poste précédent, quatre ans spécialisés et logiciels Revit/photométrie non vérifiables.',
  'Lighting Designer 12/2013 to 11/2014; Architectural and Electrical Design/Drafter; Bachelor of Fine Arts : Interior Architecture'),
 ('3693580717','18795567','0',
  'Master en design industriel et expérience de produits de consommation/IoT ; ce parcours ne correspond pas au diplôme architectural/interior design et aux quatre ans de lighting design de bâtiments explicitement demandés.',
  'Master of Industrial Design; consumer products, packaging design, iPhone cases/accessories'),
 ('3697393455','14790629','0',
  'Management du support client et ventes dans l’aérien documentés ; parcours présenté hors exploitation de magasins. Pilotage multi-sites retail, merchandising et responsabilité P&L demandés non étayés ; aucun diplôme présenté.',
  'Senior Manager of Customer Support; major airline customers; Lead Flight Attendant'),
 ('3697393455','34554248','',
  'BA/MBA, exploitation en restauration, profit, budget et formation d’équipe documentés. Expérience de management de plusieurs magasins et supervision d’Area Leaders non vérifiables : adéquation partielle à clarifier.',
  'Master of Business Administration; Owner / Chef; Kitchen Manager; 28% profit in first year'),
 ('3697393455','57262959','',
  'Bachelor business/HR, merchandising, budgets et management de quinze collaborateurs documentés. Responsabilité P&L et exploitation d’un réseau de magasins non établies malgré des compétences transférables.',
  'Bachelor of Arts : Business Management/Human Resource Management; Merchandise Manager; Managed 15 data entry / order specialists'),
 ('3697393455','34303500','0',
  'Bachelor et vente/négociation documentés ; direction commerciale de télécommunications et formation en restauration, sans parcours de gestion opérationnelle multi-magasins ni cinq à dix ans associés à une responsabilité P&L étayés.',
  'Sales Director 10/2015 to Current; telecommunications firm; Store Trainer & Key Holder'),
 ('3697393455','23190306','0',
  'Forte expérience retail, P&L et équipe de vingt-cinq personnes. Diplômes présentés : lycée et associate degree, sans BS/BA exigé ; expérience décrite au niveau magasin, non au niveau réseau demandé.',
  'Managed team of 25; Controlled profit and loss daily; Associates Degree : Business Management'),
 ('3693066882','17189156','1',
  'Diplôme de lycée déclaré ; plusieurs années en banque dont Lead Teller, traitement des chèques, équilibre de caisse, résolution de problèmes et produits bancaires : exigences professionnelles étayées.',
  'High School Diploma; Lead Teller 01/2013 to 01/2014; daily cash balancing'),
 ('3693066882','41950126','1',
  'Bachelor en business et expériences explicites de Branch Representative/Teller Manager : transactions, caisse, relation client et conformité. Le titre initial Landscape Technician ne reflète pas le contenu détaillé, retenu pour le jugement.',
  'Bachelor of Science : Business Administration; Teller Manager; all cash-related responsibilities'),
 ('3693066882','21856577','1',
  'Diplôme de lycée et longue expérience de Branch Banker documentés ; ouverture de comptes, service client, transactions et fonctions de teller explicitement réalisées.',
  'High School Diploma; Branch Banker III; Perform Teller functions as required'),
 ('3693066882','18208580','1',
  'Bachelor business/finance déclaré et expérience bancaire depuis teller jusqu’à assistant manager ; relation client, ventes de produits, gestion des risques et supervision des opérations documentées.',
  'Bachelor : Business Finance/ HR Management; Joined BBVA Compass as a Part-Time teller'),
 ('3693066882','40088790','1',
  'Bachelor déclaré et expérience bancaire/service client depuis 2007 ; ouverture de comptes, traitement des demandes, recommandations et conformité correspondent au poste. Le bachelor bancaire n’est pas exigé.',
  'Bachelor\'s Degree, Social Work; Telephone Banker/ Customer Service Representative; opening Consumer and Business accounts'),
]

REEXAMEN = {
 '11174187': ('0',
  'Expérience med/surg et management étayés. Le CV recherche explicitement du temps partiel à proximité du domicile, incompatible avec les horaires à temps plein du contrat intérimaire. RN Diploma seulement, bachelor et certifications actuelles non démontrés ; aucune qualification supplémentaire supposée.',
  'Currently looking for Part Time RN; not more than 30 minute drive; 1976 RN Diploma'),
 '24219583': ('',
  'BSN, supervision subaiguë et pratique med/surg établis. Les dates « Current » n’ont pas de date de référence ; trois ans med/surg et leadership en soins aigus ne peuvent être établis. Licence/ACLS expirent en 2016, BLS en 2017 : aucun renouvellement supposé, validité à la candidature indécidable sur ce CV ancien.',
  '09/2013 to Current Registered Nurse, Supervisor; 02/2015 to Current Registered Nurse; ACLS (exp. 09/2016)'),
 '13998435': ('',
  'Bachelor/master interior design, AutoCAD et conception complète de projets d’éclairage établis. Poste Lighting Designer daté 10/1995–04/1997 ; huit ans de CAO MEP incluant éclairage ne prouvent pas quatre ans comme concepteur lumière. Revit, AGI32/équivalent et calculs photométriques non documentés : impossible de confirmer ou exclure la maîtrise réelle.',
  'Lighting Designer 10/1995 to 04/1997; CAD Operator/Designer 07/1997 to 07/2005; Electrical (Power & Lighting)'),
 '10748989': ('',
  'Bachelor interior architecture, AutoCAD, projets Rex Hospital/Duke Stadium et documents de construction établis. Poste Lighting Designer 12/2013–11/2014 ; le poste architectural/électrique antérieur ne précise pas la part lumière. Les quatre ans spécialisés, Revit, AGI32/équivalent et LED ne sont pas vérifiables ; aucune maîtrise supposée.',
  'Lighting Designer 12/2013 to 11/2014; Architectural and Electrical Design/Drafter 03/2008 to 12/2013; Lighting Design for Rex Hospital and Duke Stadium Press Tower'),
 '34554248': ('0',
  'BA/MBA, gestion de restauration et budget/profit documentés. Les expériences opérationnelles décrivent une entreprise de traiteur, une cuisine et un rôle d’assistant restaurant, pas un réseau de magasins ni la supervision d’Area Leaders. Les interventions dans trois États sont RH ; elles ne démontrent pas l’exploitation multi-unités requise. Dossier insuffisamment aligné sur cette mission centrale.',
  'HR GENERALIST; competencies for 25 positions company-wide in three states; Owner / Chef; Kitchen Manager'),
 '57262959': ('0',
  'Bachelor business/HR, merchandising produit, budgets et équipe de quinze personnes établis. Expériences centrées sur RH/formation, vente directe et développement d’articles ; ni exploitation de magasins en réseau ni responsabilité P&L de ce périmètre documentées. Gérer un budget produit n’est pas assimilé à diriger 100–150 magasins.',
  'Training & Development Specialist/HR; Merchandise Manager/Human Resource Manager; Managed budgets associated with new product development'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected = [*sorted((ROOT/'app').glob('*')), ROOT/'notebooks/smarthire_nlp.ipynb',
                 *sorted(DIRECTORY.glob('annotations_[AB].csv')), DIRECTORY/'annotations_consensus.csv']
    before = {str(p.relative_to(ROOT)): sha(p) for p in protected if p.is_file()}
    backup = DIRECTORY/'avant_reexamen_automatique'
    if not backup.exists():
        backup.mkdir()
        for name in ['annotations_automatiques.csv','precision_at_5_automatique.json',
                     'precision_at_5_automatique_par_offre.csv','precision_at_5_automatique.png',
                     'bilan_evaluation_automatique.md']:
            if (DIRECTORY/name).is_file():
                shutil.copyfile(DIRECTORY/name,backup/name)
    jobs = pd.read_csv(DIRECTORY/'offres.csv', dtype=str, keep_default_na=False).set_index('job_id')
    cvs = pd.read_csv(DIRECTORY/'cv_prives.csv', dtype=str, keep_default_na=False).set_index('cv_id')
    pairs = pd.read_csv(DIRECTORY/'annotations_consensus.csv', dtype=str, keep_default_na=False)[['job_id','cv_id']]
    frame = pd.DataFrame(REVIEWS, columns=['job_id','cv_id','relevance','justification','evidence_cv'])
    revisions=[]
    for cv_id,(label,reason,evidence) in REEXAMEN.items():
        index=frame.index[frame.cv_id.eq(cv_id)].item()
        revisions.append({'job_id':frame.at[index,'job_id'],'cv_id':cv_id,
                          'previous_relevance':frame.at[index,'relevance'],
                          'relevance':label,'justification':reason,'evidence_cv':evidence})
        frame.loc[index,['relevance','justification','evidence_cv']]=[label,reason,evidence]
    pd.DataFrame(revisions).to_csv(DIRECTORY/'reexamen_6_paires.csv',index=False,encoding='utf-8-sig')
    assert len(frame) == 25 and not frame.duplicated(['job_id','cv_id']).any()
    assert set(map(tuple,frame[['job_id','cv_id']].values)) == set(map(tuple,pairs.values))
    assert frame.relevance.isin(['','0','1']).all()
    assert frame.cv_id.isin(cvs.index).all() and frame.job_id.isin(jobs.index).all()
    frame['annotation_type'] = 'automatique_assistant_non_humaine'
    frame['status'] = frame.relevance.map({'':'indetermine','0':'non_pertinent','1':'pertinent'})
    # Décisions figées avant toute lecture du classement. Pas de colonne cosine lue.
    frame.to_csv(DIRECTORY/'annotations_automatiques.csv', index=False, encoding='utf-8-sig')
    annotation_hash = sha(DIRECTORY/'annotations_automatiques.csv')
    ranking = pd.read_csv(DIRECTORY/'classement_prive.csv', usecols=['job_id','cv_id','rank'],
                          dtype={'job_id':str,'cv_id':str})
    result = precision_at_5(ranking, frame)
    result.update({'annotation_type':'automatique_assistant_non_humaine',
                   'label':'Évaluation pilote automatique, sans validation humaine',
                   'review_round':2,'reexamined_pairs':6,'changed_indeterminate_to_zero':3,
                   'annotations_sha256':annotation_hash,'similarity_scores_used_for_judgments':False,
                   'pairs_total':len(frame),'judged_pairs':int(frame.relevance.ne('').sum()),
                   'relevant_pairs':int(frame.relevance.eq('1').sum()),
                   'non_relevant_pairs':int(frame.relevance.eq('0').sum()),
                   'indeterminate_pairs':int(frame.relevance.eq('').sum())})
    summary = pd.DataFrame(result['per_offer'])
    summary['title'] = summary.job_id.map(jobs.title)
    summary['relevant_judged'] = summary.job_id.map(frame.assign(positive=frame.relevance.eq('1')).groupby('job_id').positive.sum())
    summary['indeterminate'] = 5-summary.judged
    summary.to_csv(DIRECTORY/'precision_at_5_automatique_par_offre.csv',index=False,encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(13.33,7.5),layout='constrained')
    labels=['RN Manager','Stage Industrial Design','Senior Lighting Designer','Market Leader','Client Service (Teller)']
    for i,row in summary.iterrows():
        if pd.notna(row.precision_at_5):
            value=row.precision_at_5*100
            ax.bar(i,value,color='#6451c7',width=.58)
            ax.text(i,value+3,f'{value:.0f} %',ha='center',fontsize=15,fontweight='bold')
        else:
            ax.axvspan(i-.29,i+.29,facecolor='#eeeeee',hatch='///',edgecolor='#cccccc',zorder=0)
            ax.text(i,48,f'Non calculée\n{int(row.judged)}/5 jugées',ha='center',fontsize=12,color='#555555')
    mean=result['mean_precision_at_5_fully_judged']
    if mean is not None:
        ax.axhline(mean*100,color='#ba6228',ls='--',label=f'Moyenne des {result["offers_fully_judged"]} offres admissibles : {mean*100:.1f} %')
        ax.legend(loc='upper left',fontsize=12)
    ax.set_xticks(range(5),labels,rotation=12,ha='right',fontsize=11)
    ax.set_yticks(np.arange(0,101,20));ax.set_ylim(0,115)
    ax.set_ylabel('Precision@5 (%)',fontsize=13)
    ax.set_title('Évaluation pilote automatique, sans validation humaine\nMiniLM — jugements textuels, sans scores cosinus',fontsize=17,pad=18)
    ax.spines[['top','right']].set_visible(False)
    fig.supxlabel(f'{len(frame)} paires · {result["indeterminate_pairs"]} indéterminées · couverture : {result["offers_fully_judged"]}/5 offres · aucune validation humaine',fontsize=12)
    fig.savefig(DIRECTORY/'precision_at_5_automatique.png',dpi=300);plt.close(fig)
    assert before == {str(p.relative_to(ROOT)):sha(p) for p in protected if p.is_file()}
    result['application_notebook_human_annotations_unchanged']=True
    (DIRECTORY/'precision_at_5_automatique.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines=['# Évaluation pilote automatique, sans validation humaine',
           '', 'Date : 27 octobre 2026. Annotateur : assistant IA ; aucun jugement humain.',
           'Les décisions ont été établies par lecture des cinq offres et des 23 CV distincts (25 paires).',
           'Le script enregistre ces décisions ; il ne lance aucun modèle évaluateur ni appel réseau.',
           'Les scores MiniLM et les catégories SVM n’ont pas été utilisés pour juger les paires.',
           'Deuxième lecture : six paires réexaminées, trois reclassées à 0, trois maintenues indéterminées. Aucun nouveau document reçu.',
           'Historique antérieur conservé dans avant_reexamen_automatique/. Les 19 autres décisions sont inchangées.',
           '', '## Critères',
           '1 : compétences, expériences et formation étayent les missions centrales, sans incompatibilité professionnelle explicite.',
           '0 : inadéquation documentée du parcours aux missions centrales ou contradiction d’une exigence professionnelle explicite.',
           'Vide : adéquation plausible, mais exigence décisive non vérifiable. Un 0 décrit le dossier fourni, pas une absence certaine de compétence.',
           'Une simple absence de mot-clé ne suffit pas à un jugement négatif. Aucun seuil de similarité ni quota de positifs.',
           'Inscription étudiante seulement fortement préférée pour le stage : pas assimilée à une obligation.',
           'Niveau senior seul : pas un motif d’exclusion. Mobilité, disponibilité et autorisation de travail ne sont pas inférées ; elles restent hors du score d’adéquation professionnelle.',
           'Validité actuelle des diplômes/licences non vérifiée. Aucune inférence de genre, âge ou origine.',
           '', '## Résultats',
           f'- {result["judged_pairs"]}/25 paires jugées : {result["relevant_pairs"]} pertinentes, {result["non_relevant_pairs"]} non pertinentes, {result["indeterminate_pairs"]} indéterminées.',
           f'- {result["offers_fully_judged"]}/5 offres admissibles à Precision@5.',
           f'- Moyenne conditionnelle aux offres entièrement jugées : {mean:.2%}.' if mean is not None else '- Aucune moyenne calculable.',
           '- Aucune moyenne globale sur les cinq offres : les offres incomplètes sont exclues, jamais mises à zéro.', '',
           '| Offre | Jugées | Pertinentes connues | Precision@5 |','|---|---:|---:|---:|']
    for row in summary.itertuples():
        metric=f'{row.precision_at_5:.0%}' if pd.notna(row.precision_at_5) else 'Non disponible'
        lines.append(f'| {row.title} | {row.judged}/5 | {row.relevant_judged} | {metric} |')
    lines += ['', '## Limites',
              'Petit échantillon : cinq offres choisies aléatoirement avant les scores, non représentatif garanti du catalogue.',
              'Un seul évaluateur automatique, sans mesure d’accord ni référence humaine indépendante ; erreurs de lecture et choix de critères possibles.',
              'La moyenne porte seulement sur les offres complètes : biais de sélection, pas une estimation de la performance générale.',
              'Les postes réglementés/spécialisés ont davantage de critères invérifiables ; leur exclusion peut rendre la moyenne optimiste.',
              'CV anciens, dates masquées par endroits, titres parfois incohérents et contenu déclaratif non authentifié.',
              'Diplômes et trajectoires professionnelles peuvent être des proxies socioéconomiques ; aucun test d’équité de genre ou d’origine réalisé.',
              'Les résultats évaluent un pool Top 5, pas le rappel, la qualité de tout le classement ou une décision d’embauche.',
              'Aucun modèle réentraîné ; application, notebook et annotations humaines inchangés. Textes non envoyés à un service externe par le script.',
              '', '## Reproduction du calcul',
              '` .\\.venv\\Scripts\\python.exe -B evaluation/automatic_pilot_review.py `',
              'Les jugements sont fixés dans REVIEWS ; leur reproduction n’est pas une nouvelle annotation indépendante.']
    (DIRECTORY/'bilan_evaluation_automatique.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=True))


if __name__=='__main__':
    main()
