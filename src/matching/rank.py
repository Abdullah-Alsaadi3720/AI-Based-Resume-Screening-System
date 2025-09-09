"""Cosine similarity ranking utilities."""
from __future__ import annotations

from typing import List, Tuple
import numpy as np


def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between rows of A and rows of B.

    Assumes rows are not necessarily normalized.
    """
    # safe normalization
    A_norm = np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = np.linalg.norm(B, axis=1, keepdims=True)
    A_norm[A_norm == 0] = 1.0
    B_norm[B_norm == 0] = 1.0
    return (A @ B.T) / (A_norm * B_norm.T)


def rank_candidates_for_job(job_emb: np.ndarray, candidate_embs: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
    """Return top_k candidate indices and scores for a single job embedding.

    job_emb: (d,)
    candidate_embs: (n, d)
    returns: list of (idx, score) sorted desc
    """
    if job_emb.ndim == 1:
        job_emb = job_emb.reshape(1, -1)
    sims = cosine_similarity_matrix(candidate_embs, job_emb).reshape(-1)
    idx = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in idx]


def rank_jobs_for_candidate(candidate_emb: np.ndarray, job_embs: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
    if candidate_emb.ndim == 1:
        candidate_emb = candidate_emb.reshape(1, -1)
    sims = cosine_similarity_matrix(candidate_emb, job_embs).reshape(-1)
    idx = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in idx]
