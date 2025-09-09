import numpy as np
import pytest
from src.matching.rank import cosine_similarity_matrix, rank_candidates_for_job
from src.eval.ranking import precision_at_k, ndcg_at_k


def test_cosine_matrix_identity():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    sims = cosine_similarity_matrix(A, A)
    assert sims.shape == (2, 2)
    assert sims[0, 0] == pytest.approx(1.0)


def test_rank_and_metrics():
    # three candidates; candidate 0 is perfect match
    job = np.array([1.0, 0.0])
    cands = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    ranked = rank_candidates_for_job(job, cands, top_k=3)
    ids = [i for i, _ in ranked]
    assert ids[0] == 0
    p = precision_at_k([0], ids, k=1)
    assert p == 1.0
    n = ndcg_at_k([0], ids, k=3)
    assert n >= 0.0
