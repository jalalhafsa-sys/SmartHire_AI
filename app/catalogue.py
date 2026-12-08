"""Filtres de vue : aucune mutation du catalogue de référence."""
import numpy as np


def positions(jobs, title='', keywords=''):
    mask=np.ones(len(jobs),dtype=bool)
    if title.strip():
        mask &= jobs.title.str.contains(title.strip(),case=False,regex=False).to_numpy()
    if keywords.strip():
        mask &= (jobs.title.str.contains(keywords.strip(),case=False,regex=False) |
                 jobs.description.str.contains(keywords.strip(),case=False,regex=False)).to_numpy()
    return np.flatnonzero(mask)


def paginate(indices, page, size=10):
    return indices[(page-1)*size:page*size]


def matching_view(jobs, scores, title='', keywords='', minimum=-1.):
    """Même classement stable que nlp.recommend, avec un filtre de titre distinct.

    Ne copier que les cinq lignes finales, pas les 100 Mo de descriptions.
    """
    scores = np.asarray(scores)
    if scores.shape != (len(jobs),) or not np.isfinite(scores).all():
        raise ValueError('Scores incompatibles avec les offres.')
    indices = positions(jobs, title, keywords)
    indices = indices[scores[indices] >= minimum]
    indices = indices[np.argsort(-scores[indices], kind='stable')][:5]
    result = jobs.iloc[indices].copy()
    result['similarite'] = scores[indices]
    result['position_source'] = indices
    return result
