import pandas as pd
import pytest
from evaluation.quick_matching import precision_at_5


def frames(labels):
    ranking = pd.DataFrame({'job_id': ['j']*5, 'cv_id': list('abcde'), 'rank': range(1,6)})
    annotations = ranking[['job_id','cv_id']].copy()
    annotations['relevance'] = labels
    return ranking, annotations


def test_unjudged_is_unavailable():
    result = precision_at_5(*frames(['1','0','1','','0']))
    assert result['mean_precision_at_5_fully_judged'] is None
    assert not result['complete']


def test_real_formula_on_synthetic_unit_fixture():
    result = precision_at_5(*frames(['1','0','1','0','1']))
    assert result['mean_precision_at_5_fully_judged'] == .6
    assert result['complete']


def test_invalid_annotation_rejected():
    with pytest.raises(ValueError):
        precision_at_5(*frames(['1','2','','','']))


def test_missing_pair_rejected():
    r,a = frames(['']*5)
    with pytest.raises(ValueError):
        precision_at_5(r,a.iloc[:4])
