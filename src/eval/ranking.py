"""Ranking metrics: Precision@k, Recall@k, MAP, MRR, NDCG@k, and ranking diversity."""
from __future__ import annotations

from typing import List, Sequence
import numpy as np


def precision_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    """Proportion of retrieved items that are relevant."""
    topk = list(pred_ids)[:k]
    if not true_ids or not topk:
        return 0.0
    hits = sum(1 for i in topk if i in true_ids)
    return hits / k


def recall_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    """Proportion of relevant items that are retrieved."""
    if not true_ids:
        return 0.0
    topk = list(pred_ids)[:k]
    hits = sum(1 for i in topk if i in true_ids)
    return hits / len(true_ids)


def mean_average_precision(true_ids_list: List[Sequence[int]], pred_ids_list: List[Sequence[int]], k: int) -> float:
    """Mean Average Precision across multiple queries."""
    if not true_ids_list:
        return 0.0
    
    aps = []
    for true_ids, pred_ids in zip(true_ids_list, pred_ids_list):
        ap = average_precision_at_k(true_ids, pred_ids, k)
        aps.append(ap)
    
    return float(np.mean(aps)) if aps else 0.0


def average_precision_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    """Average Precision for a single query."""
    if not true_ids:
        return 0.0
    
    topk = list(pred_ids)[:k]
    score = 0.0
    hits = 0
    
    for i, pred_id in enumerate(topk, 1):
        if pred_id in true_ids:
            hits += 1
            score += hits / i
    
    return score / min(len(true_ids), k)


def reciprocal_rank(true_ids: Sequence[int], pred_ids: Sequence[int]) -> float:
    """Reciprocal rank of first relevant item."""
    for i, pred_id in enumerate(pred_ids, 1):
        if pred_id in true_ids:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(true_ids_list: List[Sequence[int]], pred_ids_list: List[Sequence[int]]) -> float:
    """Mean Reciprocal Rank across multiple queries."""
    if not true_ids_list:
        return 0.0
    
    mrrs = [reciprocal_rank(true_ids, pred_ids) 
            for true_ids, pred_ids in zip(true_ids_list, pred_ids_list)]
    
    return float(np.mean(mrrs)) if mrrs else 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain."""
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum((2 ** relevances - 1) / discounts))


def ndcg_at_k(true_ids: Sequence[int], pred_ids: Sequence[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain."""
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


def ranking_diversity(pred_ids: Sequence[int], scores: Sequence[float], k: int) -> float:
    """Measure diversity in top-k rankings using score variance.
    
    Higher variance indicates more diverse scores (less clustered).
    Returns normalized diversity [0, 1].
    """
    topk_scores = np.asarray(scores)[:k]
    if len(topk_scores) <= 1:
        return 0.0
    
    # Normalize variance to [0, 1] range
    # Max variance for binary scores is 0.25
    variance = float(np.var(topk_scores))
    normalized = min(1.0, variance / 0.25)
    
    return normalized
