"""Token-level SHAP explanations for resume-job similarity.

Uses perturbation-based analysis to show which words contribute most to similarity scores.
"""
from __future__ import annotations

from typing import List, Dict, Any, Tuple
import numpy as np
import re


def cosine_score_single(job_emb: np.ndarray, cand_emb: np.ndarray) -> float:
    num = float(np.dot(job_emb, cand_emb))
    den = float(np.linalg.norm(job_emb) * np.linalg.norm(cand_emb))
    if den == 0:
        return 0.0
    return num / den


def tokenize_text(text: str) -> List[str]:
    """Enhanced tokenization - split on whitespace and punctuation, filter stop words."""
    if not text:
        return []
    
    # Common stop words to filter out
    stop_words = {
        'and', 'or', 'but', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 
        'might', 'can', 'to', 'of', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'as', 'this',
        'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her',
        'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
    }
    
    # Split on whitespace and common punctuation, keep non-empty tokens
    tokens = re.findall(r'\b\w+\b', text.lower())
    
    # Filter: remove stop words, single characters, and duplicates while preserving order
    seen = set()
    filtered_tokens = []
    for token in tokens:
        if (len(token) > 2 and                    # At least 3 characters
            token not in stop_words and           # Not a stop word
            token not in seen):                   # Not already seen
            filtered_tokens.append(token)
            seen.add(token)
    
    return filtered_tokens


def explain_candidate_for_job(job_text: str, resume_text: str, encoder, top_k: int = 10) -> Dict[str, Any]:
    """
    Explain which words in the resume contribute most to similarity with the job.
    
    Uses perturbation analysis: remove each unique word and see how much similarity drops.
    """
    if not job_text or not resume_text:
        return {"explanations": [], "baseline_score": 0.0, "error": "Empty text"}
    
    # Get baseline similarity score
    job_emb = encoder.encode([job_text], normalize=True)[0]
    resume_emb = encoder.encode([resume_text], normalize=True)[0]
    baseline_score = cosine_score_single(job_emb, resume_emb)
    
    # Tokenize resume text (already deduplicates and filters stop words)
    unique_tokens = tokenize_text(resume_text)
    if not unique_tokens:
        return {"explanations": [], "baseline_score": baseline_score, "error": "No valid tokens"}
    
    # Calculate importance for each unique token
    token_importances = []
    
    for token in unique_tokens:
        # Create text with this token completely removed (all occurrences)
        # Use word boundaries to avoid partial matches
        pattern = r'\b' + re.escape(token) + r'\b'
        masked_text = re.sub(pattern, '', resume_text, flags=re.IGNORECASE).strip()
        
        # Clean up extra whitespace
        masked_text = re.sub(r'\s+', ' ', masked_text)
        
        # Calculate similarity without this token
        if masked_text.strip():
            masked_emb = encoder.encode([masked_text], normalize=True)[0]
            masked_score = cosine_score_single(job_emb, masked_emb)
        else:
            masked_score = 0.0
        
        # Importance = how much score dropped when we removed this token
        importance = baseline_score - masked_score
        token_importances.append((token, importance))
    
    # Sort by importance and get top-k
    token_importances.sort(key=lambda x: x[1], reverse=True)
    top_explanations = token_importances[:top_k]
    
    return {
        "explanations": [{"token": token, "importance": float(importance)} 
                        for token, importance in top_explanations if importance > 0],  # Only positive contributions
        "baseline_score": float(baseline_score),
        "total_tokens": len(unique_tokens)
    }


def explain_top_n(job_emb: np.ndarray, candidate_embs: np.ndarray, resumes: List[Dict[str, Any]], 
                  job_text: str = "", encoder=None, top_n: int = 3) -> List[Dict[str, Any]]:
    """
    Explain top N candidates with token-level importance.
    
    Args:
        job_emb: Job embedding (for ranking)
        candidate_embs: Candidate embeddings (for ranking) 
        resumes: Resume data with text
        job_text: Original job text for explanations
        encoder: Text encoder for re-encoding masked text
        top_n: Number of top candidates to explain
    """
    # Calculate similarity scores and get top candidates
    scores = [cosine_score_single(job_emb, e) for e in candidate_embs]
    idxs = np.argsort(-np.asarray(scores))[:top_n]
    
    explanations = []
    for i in idxs:
        resume = resumes[i]
        resume_text = resume.get("text", "")
        
        # Get token-level explanations if we have the necessary components
        if job_text and encoder and resume_text:
            explanation = explain_candidate_for_job(job_text, resume_text, encoder, top_k=8)
            explanations.append({
                "resume_id": resume.get("id"),
                "name": resume.get("name", "Unknown"),
                "score": float(scores[i]),
                "token_explanations": explanation.get("explanations", []),
                "baseline_score": explanation.get("baseline_score", scores[i]),
                "text": resume_text[:200] + "..." if len(resume_text) > 200 else resume_text
            })
        else:
            # Fallback to old behavior if components missing
            explanations.append({
                "resume_id": resume.get("id"),
                "name": resume.get("name", "Unknown"), 
                "score": float(scores[i]),
                "token_explanations": [],
                "text": resume_text
            })
    
    return explanations
