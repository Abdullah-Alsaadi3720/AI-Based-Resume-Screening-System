"""SHAP wrapper to explain similarity scores between a single JD and a resume corpus.

This is illustrative: we use a simple model that computes cosine similarity between precomputed embeddings.
"""
from __future__ import annotations

from typing import List, Dict, Any
import numpy as np


def cosine_score_single(job_emb: np.ndarray, cand_emb: np.ndarray) -> float:
    num = float(np.dot(job_emb, cand_emb))
    den = float(np.linalg.norm(job_emb) * np.linalg.norm(cand_emb))
    if den == 0:
        return 0.0
    return num / den


def explain_top_n(job_emb: np.ndarray, candidate_embs: np.ndarray, resumes: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
    # naive explanations: return score and top contributing dimensions (not tokens) as placeholder
    scores = [cosine_score_single(job_emb, e) for e in candidate_embs]
    idxs = np.argsort(-np.asarray(scores))[:top_n]
    out = []
    for i in idxs:
        emb = candidate_embs[i]
        # contribution by embedding dimension
        contrib = (job_emb * emb)
        top_dims = list(map(float, np.argsort(-np.abs(contrib))[:5]))
        out.append({"resume_id": resumes[i].get("id"), "score": float(scores[i]), "top_dims": top_dims, "text": resumes[i].get("text")})
    return out
