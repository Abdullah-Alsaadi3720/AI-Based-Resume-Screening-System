"""End-to-end demo pipeline: load sample data, preprocess, embed, rank, evaluate, write metrics."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import psutil
from typing import List, Dict

import numpy as np
import pandas as pd

from ..data.preprocess import parse_resume_record, clean_text
from ..data.pdf_loader import load_pdfs_from_dir
from ..embedding.encoder import get_encoder
from ..embedding.cache import EmbeddingCache
from ..matching.rank import rank_candidates_for_job
from ..eval.ranking import precision_at_k, ndcg_at_k, recall_at_k, mean_average_precision, mean_reciprocal_rank, ranking_diversity
from ..eval.fairness import compute_fairness
from ..eval.ground_truth import create_synthetic_ground_truth, save_ground_truth, load_ground_truth, get_ground_truth_for_job
from ..explain.shap_explain import explain_top_n
from ..utils.logging_config import setup_logging, get_logger

logger = get_logger(__name__)


def load_jsonl(path: str) -> List[Dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
    return out


def _pick_column(columns: List[str], candidates: List[str]) -> str:
    cols_lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return ""


def load_csv_records(path: str, kind: str = "resume") -> List[Dict]:
    """Load CSV and map common column names to our expected record keys.

    kind: 'resume' or 'job'
    """
    df = pd.read_csv(path, dtype=str, encoding="utf-8", keep_default_na=False)
    cols = list(df.columns)
    records = []
    if kind == "resume":
        id_col = _pick_column(cols, ["id", "ID", "Id"])
        text_col = _pick_column(cols, ["resume_str", "resume_text", "text", "resume", "resumehtml", "resume_html"])
        name_col = _pick_column(cols, ["name", "full_name", "candidate_name"])
        role_col = _pick_column(cols, ["role", "category", "job_category", "category_name"])
        gender_col = _pick_column(cols, ["gender_proxy", "gender", "sex"])
        for _, r in df.iterrows():
            rec = {
                "id": (r[id_col] if id_col else "") if id_col in r.index else "",
                "name": (r[name_col] if name_col else "") if name_col in r.index else "",
                "text": (r[text_col] if text_col else "") if text_col in r.index else "",
            }
            if role_col and role_col in r.index:
                rec["role"] = r[role_col]
            if gender_col and gender_col in r.index:
                rec["gender_proxy"] = r[gender_col]
            records.append(rec)
    else:
        # job
        id_col = _pick_column(cols, ["id", "ID", "job_id"])
        title_col = _pick_column(cols, ["title", "job_title", "role"])
        text_col = _pick_column(cols, ["text", "description", "job_description", "jd", "job_text"])
        for _, r in df.iterrows():
            rec = {
                "id": (r[id_col] if id_col else "") if id_col in r.index else "",
                "title": (r[title_col] if title_col else "") if title_col in r.index else "",
                "text": (r[text_col] if text_col else "") if text_col in r.index else "",
            }
            records.append(rec)
    return records


def main(args: argparse.Namespace) -> None:
    logger.info(f"Starting pipeline with model={args.model}, top_k={args.top_k}, threshold={args.threshold}")
    
    # Initialize performance tracking
    perf_stats = {
        "start_time": time.time(),
        "initial_memory_mb": psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    }
    
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    # load resumes and jobs from JSONL, CSV or directory of PDFs
    logger.info(f"Loading resumes from {args.resumes}")
    load_start = time.time()
    if os.path.isdir(args.resumes):
        resumes = load_pdfs_from_dir(args.resumes)
    elif args.resumes.lower().endswith(".csv"):
        resumes = load_csv_records(args.resumes, kind="resume")
    else:
        resumes = load_jsonl(args.resumes)
    
    logger.info(f"Loaded {len(resumes)} resumes in {time.time() - load_start:.2f}s")
    logger.info(f"Loading jobs from {args.jobs}")
    
    if args.jobs.lower().endswith(".csv"):
        jobs = load_csv_records(args.jobs, kind="job")
    else:
        jobs = load_jsonl(args.jobs)
    
    logger.info(f"Loaded {len(jobs)} job postings")

    resumes = [parse_resume_record(r) for r in resumes]
    jobs = [{"id": j.get("id"), "title": j.get("title"), "text": clean_text(j.get("text", ""))} for j in jobs]

    # Embedding with Sentence-Transformers and caching
    logger.info(f"Encoding with Sentence-Transformers model: {args.model}")
    embed_start = time.time()
    encoder = get_encoder(args.model)
    cache = EmbeddingCache()
    
    cand_texts = [r["text"] for r in resumes]
    job_texts = [j["text"] for j in jobs]
    
    # Use cache for embeddings to speed up repeated runs
    cand_embs, _ = cache.get_embeddings(cand_texts, args.model, encoder, batch_size=args.batch_size)
    job_embs, _ = cache.get_embeddings(job_texts, args.model, encoder, batch_size=args.batch_size)
    
    cand_embs = np.array(cand_embs)
    job_embs = np.array(job_embs)
    
    embed_elapsed = time.time() - embed_start
    perf_stats["embedding_seconds"] = round(embed_elapsed, 2)
    perf_stats["embedding_throughput_resumes_per_sec"] = round(len(resumes) / embed_elapsed, 2)
    
    logger.info(f"Embedding completed in {embed_elapsed:.2f}s ({len(resumes)/embed_elapsed:.2f} resumes/sec)")
    logger.info(f"Embedding cache stats: {cache.cache_stats()}")

    # Generate and load ground truth labels
    logger.info("Generating synthetic ground truth labels for fairness evaluation...")
    ground_truth_labels = create_synthetic_ground_truth(resumes, jobs)
    
    # Save ground truth to artifacts
    os.makedirs("artifacts", exist_ok=True)
    ground_truth_path = "artifacts/ground_truth.csv"
    save_ground_truth(ground_truth_labels, ground_truth_path)
    
    # Load as dict for quick lookup during evaluation
    gt_labels = load_ground_truth(ground_truth_path)
    logger.info(f"Loaded {len(gt_labels)} ground truth labels")

    reports = []
    selections = []
    
    # Collect metrics for aggregation
    all_precisions = []
    all_recalls = []
    all_ndcgs = []
    all_mrrs = []
    all_diversities = []
    
    for ji, job in enumerate(jobs):
        logger.info(f"Processing job {job.get('id')} ({ji+1}/{len(jobs)})")
        
        # Rank candidates using cosine similarity between embeddings
        ranked = rank_candidates_for_job(job_embs[ji], cand_embs, top_k=args.top_k)
        
        ids = [resumes[i]["id"] for i, _ in ranked]
        scores = [s for _, s in ranked]
        
        # Determine relevant candidates using relevance threshold
        relevance_threshold = args.relevance_threshold
        
        # Evaluate only the top_k candidates that were actually ranked/returned
        top_k_candidates = ranked[:args.top_k]
        true_ids = []
        for idx, score in top_k_candidates:
            if score >= relevance_threshold:
                true_ids.append(resumes[idx]["id"])
        
        p_at_k = precision_at_k(true_ids, ids, args.top_k)
        r_at_k = recall_at_k(true_ids, ids, args.top_k)
        ndcg = ndcg_at_k(true_ids, ids, args.top_k)
        mrr = 0.0
        for i, pred_id in enumerate(ids, 1):
            if pred_id in true_ids:
                mrr = 1.0 / i
                break
        diversity = ranking_diversity(ids, scores, args.top_k)
        
        all_precisions.append(p_at_k)
        all_recalls.append(r_at_k)
        all_ndcgs.append(ndcg)
        all_mrrs.append(mrr)
        all_diversities.append(diversity)

        # Generate token-level explanations for top candidates
        job_text = job.get("text", "")
        explanations = explain_top_n(
            job_embs[ji], cand_embs, resumes, 
            job_text=job_text, encoder=encoder, top_n=min(3, args.top_k)
        )

        # build top_k details for this job (id, name, score, role, short text snippet)
        top_k_list = []
        for idx, sc in ranked:
            r = resumes[idx]
            snippet = (r.get("text") or "")[:240]
            top_k_list.append({
                "resume_id": r.get("id"),
                "name": r.get("name"),
                "score": float(sc),
                "role": r.get("role"),
                "snippet": snippet,
            })

        # Capture optional structured job criteria if present in the JSONL/CSV
        job_criteria = {
            "required_skills": job.get("required_skills", []),
            "nice_to_have_skills": job.get("nice_to_have_skills", []),
            "min_experience_years": job.get("min_experience_years"),
            "education_level": job.get("education_level"),
        }

        reports.append({
            "job_id": job["id"], 
            "precision_at_k": p_at_k,
            "recall_at_k": r_at_k,
            "ndcg_at_k": ndcg,
            "mrr": mrr,
            "diversity": diversity,
            "top_k": top_k_list,
            "explanations": explanations,
            "job_criteria": job_criteria,
        })

        # convert to binary selection using threshold on score or top_k
        for (idx, sc) in ranked:
            sel = sc >= args.threshold
            selections.append({
                "resume_id": resumes[idx]["id"], 
                "job_id": job["id"], 
                "score": sc, 
                "selected": sel, 
                "gender_proxy": resumes[idx].get("gender_proxy"),
                "relevant": sc >= args.relevance_threshold  # True if meets relevance threshold
            })

    # compute aggregated metrics
    avg_prec = float(np.mean(all_precisions)) if all_precisions else 0.0
    avg_recall = float(np.mean(all_recalls)) if all_recalls else 0.0
    avg_ndcg = float(np.mean(all_ndcgs)) if all_ndcgs else 0.0
    avg_mrr = float(np.mean(all_mrrs)) if all_mrrs else 0.0
    avg_diversity = float(np.mean(all_diversities)) if all_diversities else 0.0

    # fairness: prepare arrays using GROUND TRUTH labels instead of threshold-based
    # y_true = ground truth relevance from synthetic labels
    # y_pred = whether candidate was selected (based on threshold)
    y_true = []
    y_pred = []
    sens = []
    
    for s in selections:
        resume_id = s["resume_id"]
        job_id = s["job_id"]
        
        # Get ground truth label for this pair
        gt_label = gt_labels.get((resume_id, job_id), 0)
        y_true.append(gt_label)
        
        # Prediction: whether system selected this candidate
        y_pred.append(1 if s["selected"] else 0)
        
        # Sensitive attribute: gender proxy
        sens.append(s.get("gender_proxy", "unknown"))
    
    fairness = compute_fairness(y_true, y_pred, sens)
    logger.info(f"Fairness metrics computed: {fairness}")
    
    # Finalize performance stats
    perf_stats["total_elapsed_seconds"] = round(time.time() - perf_stats["start_time"], 2)
    perf_stats["peak_memory_mb"] = round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 2)
    perf_stats["peak_memory_gb"] = round(perf_stats["peak_memory_mb"] / 1024, 3)
    perf_stats["num_resumes"] = len(resumes)
    perf_stats["num_jobs"] = len(jobs)

    out = {
        "avg_precision_at_k": avg_prec, 
        "avg_recall_at_k": avg_recall,
        "avg_ndcg_at_k": avg_ndcg,
        "avg_mrr": avg_mrr,
        "avg_ranking_diversity": avg_diversity,
        "fairness": fairness, 
        "performance": perf_stats,
        "per_job": reports
    }

    os.makedirs("artifacts", exist_ok=True)
    with open(os.path.join("artifacts", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    
    logger.info(f"Metrics saved to artifacts/metrics.json")
    logger.info(f"Performance: {perf_stats['total_elapsed_seconds']}s total, {perf_stats['embedding_throughput_resumes_per_sec']:.2f} resumes/sec, {perf_stats['peak_memory_gb']:.2f} GB peak memory")

    # write a human-readable ranking report
    lines = []
    lines.append("AI Resume Screening - Run Report")
    lines.append("=" * 60)
    lines.append(f"Model: {args.model}")
    lines.append(f"Total jobs: {len(jobs)}, Total candidates: {len(resumes)}")
    lines.append("")
    lines.append("Performance Metrics:")
    lines.append(f"  Total time: {perf_stats['total_elapsed_seconds']} seconds")
    lines.append(f"  Embedding time: {perf_stats['embedding_seconds']} seconds")
    lines.append(f"  Embedding throughput: {perf_stats['embedding_throughput_resumes_per_sec']:.2f} resumes/sec")
    lines.append(f"  Peak memory: {perf_stats['peak_memory_mb']:.2f} MB ({perf_stats['peak_memory_gb']:.3f} GB)")
    lines.append("")
    lines.append("Aggregated Metrics:")
    lines.append(f"  Avg Precision@k: {out.get('avg_precision_at_k'):.4f}")
    lines.append(f"  Avg Recall@k: {out.get('avg_recall_at_k'):.4f}")
    lines.append(f"  Avg NDCG@k: {out.get('avg_ndcg_at_k'):.4f}")
    lines.append(f"  Avg MRR: {out.get('avg_mrr'):.4f}")
    lines.append(f"  Avg Ranking Diversity: {out.get('avg_ranking_diversity'):.4f}")
    lines.append("")
    lines.append("Fairness metrics:")
    for k, v in out.get("fairness", {}).items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Per-job top-k rankings:")
    for job in out.get("per_job", []):
        lines.append("=" * 60)
        lines.append(f"Job: {job.get('job_id')}")
        lines.append(f"  Precision@k: {job.get('precision_at_k'):.4f}")
        lines.append(f"  Recall@k: {job.get('recall_at_k'):.4f}")
        lines.append(f"  NDCG@k: {job.get('ndcg_at_k'):.4f}")
        lines.append(f"  MRR: {job.get('mrr'):.4f}")
        lines.append(f"  Diversity: {job.get('diversity'):.4f}")
        jc = job.get("job_criteria", {})
        if any(jc.values()):
            lines.append("  Job criteria (from jobs.jsonl):")
            req_sk = jc.get("required_skills") or []
            nice_sk = jc.get("nice_to_have_skills") or []
            min_exp = jc.get("min_experience_years")
            edu_lvl = jc.get("education_level")
            if req_sk:
                lines.append(f"    required_skills: {', '.join(req_sk)}")
            if nice_sk:
                lines.append(f"    nice_to_have_skills: {', '.join(nice_sk)}")
            if min_exp is not None:
                lines.append(f"    min_experience_years: {min_exp}")
            if edu_lvl:
                lines.append(f"    education_level: {edu_lvl}")
        lines.append("  Top candidates:")
        for i, tk in enumerate(job.get("top_k", []), start=1):
            lines.append(f"    {i}. {tk.get('resume_id')} | {tk.get('name')} | role={tk.get('role')} | score={tk.get('score'):.4f}")
            snippet = tk.get('snippet')
            if snippet:
                lines.append(f"       snippet: {snippet}")
        
        # Add token-level explanations
        explanations = job.get("explanations", [])
        if explanations:
            lines.append("  Explanations:")
            for exp in explanations:
                lines.append(f"    {exp.get('name')} (score: {exp.get('score', 0):.3f})")
                token_explanations = exp.get("token_explanations", [])
                if token_explanations:
                    lines.append("      Key words:")
                    for te in token_explanations[:5]:  # Show top 5 words
                        token = te.get("token", "")
                        importance = te.get("importance", 0)
                        lines.append(f"        '{token}' → +{importance:.3f}")
                lines.append("")
    
    report_path = os.path.join("artifacts", "ranking.txt")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines))
    
    logger.info(f"Report saved to artifacts/ranking.txt")
    logger.info("Pipeline completed successfully")

    print(json.dumps(out, indent=2))



def cli_main():
    parser = argparse.ArgumentParser(description="AI-Based Resume Screening Pipeline")
    parser.add_argument("--resumes", required=True, help="Path to resumes (JSONL, CSV, or directory of PDFs)")
    parser.add_argument("--jobs", required=True, help="Path to job postings (JSONL or CSV)")
    parser.add_argument("--config", default="config.yaml", help="Configuration file path")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top candidates to return")
    parser.add_argument("--threshold", type=float, default=0.7, help="Score threshold for candidate selection")
    parser.add_argument("--relevance_threshold", type=float, default=0.5, 
                       help="Similarity threshold for considering candidates relevant in evaluation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for encoding")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Sentence-Transformers model name")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO",
                       help="Logging level")
    parser.add_argument("--log_file", default=None, help="Optional log file path")
    
    args = parser.parse_args()
    
    # Configure logging BEFORE main execution
    setup_logging(log_level=args.log_level, log_file=args.log_file, module_name=__name__)
    
    main(args)


if __name__ == "__main__":
    cli_main()
