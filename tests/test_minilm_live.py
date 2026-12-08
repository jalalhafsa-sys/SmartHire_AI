"""Contrôle réel optionnel : nécessite les dépendances NLP et les poids MiniLM."""
import os
import numpy as np
import pytest
from app import nlp


@pytest.mark.skipif(os.environ.get("SMARTHIRE_LIVE_MODEL_TEST") != "1", reason="Activer SMARTHIRE_LIVE_MODEL_TEST=1 pour charger les vrais poids MiniLM")
def test_real_minilm_matches_kaggle_export():
    jobs, embeddings = nlp.load_catalog()
    model = nlp.load_encoder()
    assert model.get_sentence_embedding_dimension() == 384
    for position in (0, len(jobs) // 2, len(jobs) - 1):
        vector = nlp.generer_embedding_document(jobs.iloc[position].texte_final, model)
        np.testing.assert_allclose(vector, embeddings[position], atol=1e-4, rtol=1e-3)
