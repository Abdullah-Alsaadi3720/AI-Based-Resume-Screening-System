"""Ranking metrics: Precision@k and NDCG@k with proxy fallback."""
from __future__ import annotations

from typing import List, Sequence
import numpy as np


def precision_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    topk = list(pred_ids)[:k]
    if not true_ids:
        return 0.0
    hits = sum(1 for i in topk if i in true_ids)
    return hits / k


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum((2 ** relevances - 1) / discounts))


def ndcg_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    # binary relevance: 1 if id in true_ids else 0
    pred = list(pred_ids)[:k]
    relevances = [1.0 if pid in true_ids else 0.0 for pid in pred]
    dcg = dcg_at_k(relevances, k)
    
    # ideal dcg: best possible ordering within the top-k
    # Only count relevant items that actually appear in the top-k
    relevant_in_topk = sum(relevances)
    if relevant_in_topk == 0:
        return 0.0
    
    # Perfect case: all relevant items at the top positions
    ideal_relevances = [1.0] * int(relevant_in_topk) + [0.0] * (k - int(relevant_in_topk))
    idcg = dcg_at_k(ideal_relevances, k)
    
    return 0.0 if idcg == 0 else min(1.0, dcg / idcg)  # Ensure NDCG <= 1.0
