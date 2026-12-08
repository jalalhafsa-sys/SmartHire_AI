"""Pilot offre -> CV : recommandations réelles, annotations aveugles, P@5 stricte."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd


def precision_at_5(ranking, annotations):
    keys = ['job_id', 'cv_id']
    if annotations.duplicated(keys).any():
        raise ValueError('Annotations dupliquées pour une paire.')
    if set(map(tuple, annotations[keys].to_numpy())) != set(map(tuple, ranking[keys].to_numpy())):
        raise ValueError('Les annotations doivent correspondre exactement aux paires préparées.')
    raw = annotations.relevance.fillna('').astype(str).str.strip()
    if not raw.isin(['', '0', '1']).all():
        raise ValueError('relevance : vide, 0 ou 1 uniquement.')
    annotations = annotations.copy()
    annotations['relevance'] = pd.to_numeric(raw.mask(raw.eq(''), np.nan))
    merged = ranking.merge(annotations[keys + ['relevance']], on=keys, validate='one_to_one')
    rows = []
    for job_id, group in merged.groupby('job_id', sort=False):
        if len(group) != 5 or group.cv_id.nunique() != 5 or set(group['rank']) != set(range(1, 6)):
            raise ValueError('Chaque offre doit avoir cinq CV distincts et les rangs 1 à 5.')
        judged = int(group.relevance.notna().sum())
        rows.append({'job_id': job_id, 'judged': judged,
                     'precision_at_5': float(group.relevance.sum() / 5) if judged == 5 else None})
    values = [r['precision_at_5'] for r in rows if r['precision_at_5'] is not None]
    return {'direction': 'offre -> CV', 'offers_total': len(rows),
            'offers_fully_judged': len(values), 'complete': len(values) == len(rows),
            'mean_precision_at_5_fully_judged': float(np.mean(values)) if values else None,
            'per_offer': rows}


def prepare(out):
    from app import nlp, recruiter
    if out.exists():
        raise ValueError('Dossier déjà présent : choisir un nouveau dossier pour préserver les annotations.')
    jobs = pd.read_csv(ROOT / 'models/jobs.csv', dtype=str, keep_default_na=False)
    # Sélection déterministe avant calcul des scores : cinq intitulés distincts,
    # descriptions >= 100 mots. Aucun choix selon la qualité des recommandations.
    eligible = jobs[jobs.description.str.split().str.len() >= 100].drop_duplicates('title')
    selected = eligible.sample(n=5, random_state=42)
    cvs, vectors = recruiter.load_cvs()
    encoder = nlp.load_encoder()
    rows = []
    for job in selected.itertuples():
        result = recruiter.search_cvs(recruiter.build_offer(job.title, job.description, ''), encoder, vectors)
        for rank, pos in enumerate(result['positions'], 1):
            rows.append({'job_id': job.job_id, 'cv_id': cvs.iloc[pos].cv_id,
                         'rank': rank, 'cosine': float(result['scores'][pos])})
    ranking = pd.DataFrame(rows)
    blind = ranking[['job_id', 'cv_id']].sample(frac=1, random_state=73).copy()
    blind['relevance'] = ''
    blind['comment'] = ''
    out.mkdir(parents=True)
    selected[['job_id', 'title', 'description']].to_csv(out / 'offres.csv', index=False)
    # Textes privés nécessaires au jugement, sans catégorie ni score : ne pas publier.
    cvs[cvs.cv_id.isin(ranking.cv_id)][['cv_id', 'texte_final']].to_csv(out / 'cv_prives.csv', index=False)
    ranking.to_csv(out / 'classement_prive.csv', index=False)
    for name in ['annotations_A.csv', 'annotations_B.csv', 'annotations_consensus.csv']:
        blind.to_csv(out / name, index=False)
    sources = ['cvs.csv', 'embeddings_cvs.npy', 'jobs.csv']
    manifest = {'selection': '5 titres distincts, descriptions >=100 mots, sample random_state=42 avant scores',
                'job_ids': selected.job_id.tolist(), 'pairs': len(ranking), 'cv_count': len(cvs),
                'model': nlp.MODEL_NAME, 'direction': 'offre -> CV',
                'source_sha256': {name: hashlib.sha256((ROOT/'models'/name).read_bytes()).hexdigest() for name in sources}}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (out / 'CONSIGNES.md').write_text('''# Pilot local : cinq offres, vingt-cinq paires

Expérience exploratoire sur le corpus préparé, pas un test indépendant de généralisation.
Donner uniquement offres.csv, cv_prives.csv et son fichier annotations_A/B.csv à chaque annotateur.
Ne pas montrer classement_prive.csv (rangs et scores), ni les catégories professionnelles.
Les textes CV restent potentiellement personnels : fichiers locaux uniquement, pas de publication.

Chaque annotateur lit les exigences obligatoires de l'offre et le CV complet.
1 = candidature justifiée par des compétences et expériences compatibles avec les exigences obligatoires.
0 = incompatibilité professionnelle explicite ou exigences obligatoires non étayées par le CV.
Vide = jugement à clarifier ; expliquer le motif dans comment. Ne pas inférer genre ou origine.
Documenter les critères propres à chaque offre avant de noter les candidats.
Conserver les jugements A/B ; discuter les désaccords puis remplir annotations_consensus.csv.
Ne jamais déduire la pertinence du score cosinus. Ne pas annoter automatiquement les manquants à zéro.

Calcul : python -B evaluation/quick_matching.py score --directory results/annotation_pilote
Seules les offres dont les cinq paires sont jugées entrent dans la moyenne ; couverture toujours affichée.
La moyenne finale sur les cinq offres exige les vingt-cinq jugements. Aucun Recall@5 n'est estimé.
''', encoding='utf-8')
    print(json.dumps({'offers': 5, 'pairs': len(ranking), 'directory': str(out)}, ensure_ascii=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'score'])
    p.add_argument('--directory', type=Path, default=ROOT/'results/annotation_pilote')
    args = p.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if args.action == 'prepare':
        prepare(args.directory)
    else:
        ranking = pd.read_csv(args.directory/'classement_prive.csv', dtype={'job_id': str, 'cv_id': str})
        annotations = pd.read_csv(args.directory/'annotations_consensus.csv', dtype=str, keep_default_na=False)
        result = precision_at_5(ranking, annotations)
        (args.directory/'precision_at_5.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
