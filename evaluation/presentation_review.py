"""Lecture locale des 25 paires et graphiques après annotation complète."""
import argparse
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from evaluation.quick_matching import precision_at_5

DIRECTORY = ROOT / 'results/annotation_pilote'


def review():
    jobs = pd.read_csv(DIRECTORY/'offres.csv', dtype=str, keep_default_na=False).set_index('job_id')
    cvs = pd.read_csv(DIRECTORY/'cv_prives.csv', dtype=str, keep_default_na=False).set_index('cv_id')
    annotations = pd.read_csv(DIRECTORY/'annotations_consensus.csv', dtype=str, keep_default_na=False)
    records = annotations.to_dict('records')
    sections, table = [], []
    esc = lambda value: html.escape(str(value), quote=True)
    for number, (job_id, job) in enumerate(jobs.iterrows(), 1):
        cards = []
        group = annotations[annotations.job_id.eq(job_id)]
        for index, row in group.iterrows():
            options = ''.join(f'<option value="{v}" {"selected" if row.relevance == v else ""}>{label}</option>'
                              for v,label in [('', 'À juger'), ('1', '1 — Pertinent'), ('0', '0 — Non pertinent')])
            cards.append(f'''<tr><td>CV {esc(row.cv_id)}</td><td><details><summary>Lire le CV complet</summary>
<p class="text">{esc(cvs.loc[row.cv_id, 'texte_final'])}</p></details></td>
<td><select data-i="{index}">{options}</select><br><input data-comment="{index}" placeholder="Motif professionnel" value="{esc(row['comment'])}"></td></tr>''')
            table.append({'offre': number, 'job_id': job_id, 'title': job.title, 'cv_id': row.cv_id,
                          'texte_cv': cvs.loc[row.cv_id, 'texte_final'], 'relevance': row.relevance})
        sections.append(f'''<section><h2>{number}. {esc(job.title)}</h2><small>Offre {job_id}</small>
<details><summary>Lire la description complète de l'offre</summary><p class="text">{esc(job.description)}</p></details>
<p>Avant de juger : relever les compétences et expériences obligatoires de cette offre.</p>
<table><thead><tr><th>CV</th><th>Informations</th><th>Votre jugement</th></tr></thead><tbody>{''.join(cards)}</tbody></table></section>''')
    payload = json.dumps(records, ensure_ascii=True).replace('<', '\\u003c')
    page = '''<!doctype html><html lang="fr"><meta charset="utf-8"><title>SmartHire — Annotation privée</title>
<style>body{font:17px/1.5 system-ui;max-width:1100px;margin:30px auto;padding:20px;color:#202638;background:#f7f8fc}
section{background:white;padding:24px;margin:24px 0;border-radius:12px}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}.text{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;color:#3939a8}button,select,input{padding:10px;margin:4px}header{position:sticky;top:0;background:#eef0ff;padding:12px;z-index:1}small{color:#555}</style>
<h1>5 offres · 25 candidatures à juger</h1>
<p>Documents privés : ne pas publier. Ordre mélangé ; rangs, scores et catégories masqués.</p>
<p><b>1</b> : compétences et expériences compatibles avec les exigences obligatoires.
<b>0</b> : incompatibilité ou exigences obligatoires non étayées. Laisser vide si indécidable, avec un commentaire.
Juger uniquement les éléments professionnels, sans inférer genre ou origine.</p>
<header><span id="progress"></span> <button id="download">Télécharger mes annotations CSV</button>
<small>Télécharger avant de fermer : aucune sauvegarde automatique.</small></header>
''' + ''.join(sections) + '<script>const rows=' + payload + ''';
function update(){document.querySelector('#progress').textContent=rows.filter(r=>r.relevance==='0'||r.relevance==='1').length+'/25 jugements';}
document.querySelectorAll('select').forEach(s=>s.addEventListener('change',()=>{rows[Number(s.dataset.i)].relevance=s.value;update()}));
document.querySelectorAll('input').forEach(s=>s.addEventListener('input',()=>{rows[Number(s.dataset.comment)].comment=s.value}));
document.querySelector('#download').onclick=()=>{const q=x=>String(x??'').includes('"')||/[\\r\\n,]/.test(String(x??''))?'"'+String(x??'').replaceAll('"','""')+'"':String(x??'');
const cols=['job_id','cv_id','relevance','comment'];const csv=cols.join(',')+'\\r\\n'+rows.map(r=>cols.map(k=>q(r[k])).join(',')).join('\\r\\n');
const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='annotations_consensus.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};update();
</script></html>'''
    (DIRECTORY/'lecture_annotation.html').write_text(page, encoding='utf-8')
    pd.DataFrame(table).to_csv(DIRECTORY/'tableau_25_paires.csv', index=False)
    print('Page prête :', DIRECTORY/'lecture_annotation.html')


def charts():
    ranking = pd.read_csv(DIRECTORY/'classement_prive.csv', dtype={'job_id': str, 'cv_id': str})
    annotations = pd.read_csv(DIRECTORY/'annotations_consensus.csv', dtype=str, keep_default_na=False)
    result = precision_at_5(ranking, annotations)
    (DIRECTORY/'precision_at_5.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    if not result['complete']:
        print(f"Graphiques non générés : {sum(r['judged'] for r in result['per_offer'])}/25 jugements. Precision@5 finale indisponible.")
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    jobs = pd.read_csv(DIRECTORY/'offres.csv', dtype=str).set_index('job_id')
    frame = pd.DataFrame(result['per_offer'])
    frame['title'] = frame.job_id.map(jobs.title)
    frame.to_csv(DIRECTORY/'resultats_pour_slides.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    labels = [f'Offre {i+1}' for i in range(len(frame))]
    values = frame.precision_at_5.to_numpy()*100
    bars = ax.bar(labels, values, color='#6251c7')
    ax.bar_label(bars, labels=[f'{v:.0f} %' for v in values], padding=4)
    mean = result['mean_precision_at_5_fully_judged']*100
    ax.axhline(mean, color='#c45e20', linestyle='--', label=f'Moyenne : {mean:.1f} %')
    ax.set(ylim=(0,110), ylabel='Precision@5 (%)', title='MiniLM — pilote : 5 offres, 25 jugements humains')
    ax.legend(); fig.savefig(DIRECTORY/'precision_at_5_slides.png', dpi=300); plt.close(fig)
    judged = ranking.merge(annotations, on=['job_id','cv_id'], validate='one_to_one')
    matrix = judged.pivot(index='job_id', columns='rank', values='relevance').loc[frame.job_id].astype(int)
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.imshow(matrix, vmin=0, vmax=1, cmap=matplotlib.colors.ListedColormap(['#ebc0bc','#b6d6bc']))
    for i in range(5):
        for j in range(5): ax.text(j,i,str(matrix.iloc[i,j]),ha='center',va='center')
    ax.set_xticks(range(5),[f'Rang {i}' for i in range(1,6)])
    ax.set_yticks(range(5),labels)
    ax.set_title('Jugements humains : 1 = pertinent ; 0 = non pertinent')
    fig.savefig(DIRECTORY/'jugements_top5_slides.png', dpi=300); plt.close(fig)
    print(json.dumps(result, indent=2)); print('Deux graphiques PNG 300 dpi générés.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['review','charts'])
    args = parser.parse_args()
    review() if args.action == 'review' else charts()
