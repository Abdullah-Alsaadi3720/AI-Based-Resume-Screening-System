"""End-to-end demo pipeline: load sample data, preprocess, embed, rank, evaluate, write metrics."""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import List, Dict

import numpy as np
import pandas as pd

from ..data.preprocess import parse_resume_record, clean_text
from ..embedding.encoder import get_encoder
from ..matching.rank import rank_candidates_for_job
from ..eval.ranking import precision_at_k, ndcg_at_k
from ..eval.fairness import compute_fairness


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
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    # load resumes and jobs from JSONL or CSV
    if args.resumes.lower().endswith(".csv"):
        resumes = load_csv_records(args.resumes, kind="resume")
    else:
        resumes = load_jsonl(args.resumes)

    if args.jobs.lower().endswith(".csv"):
        jobs = load_csv_records(args.jobs, kind="job")
    else:
        jobs = load_jsonl(args.jobs)

    resumes = [parse_resume_record(r) for r in resumes]
    jobs = [{"id": j.get("id"), "title": j.get("title"), "text": clean_text(j.get("text", ""))} for j in jobs]

    encoder = get_encoder(args.model)
    cand_texts = [r["text"] for r in resumes]
    job_texts = [j["text"] for j in jobs]

    cand_embs = encoder.encode(cand_texts, batch_size=args.batch_size)
    job_embs = encoder.encode(job_texts, batch_size=args.batch_size)

    reports = []
    selections = []
    for ji, job in enumerate(jobs):
        ranked = rank_candidates_for_job(job_embs[ji], cand_embs, top_k=args.top_k)
        ids = [resumes[i]["id"] for i, _ in ranked]
        scores = [s for _, s in ranked]
        
        # New similarity-based relevance: candidates with score >= threshold are considered relevant
        relevance_threshold = args.relevance_threshold  # configurable threshold for relevance
        
        # Evaluate only the top_k candidates that were actually ranked/returned
        top_k_candidates = ranked[:args.top_k]
        true_ids = []
        for idx, score in top_k_candidates:
            if score >= relevance_threshold:
                true_ids.append(resumes[idx]["id"])
        
        p_at_k = precision_at_k(true_ids, ids, args.top_k)
        ndcg = ndcg_at_k(true_ids, ids, args.top_k)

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

        reports.append({"job_id": job["id"], "precision_at_k": p_at_k, "ndcg_at_k": ndcg, "top_k": top_k_list})

        # convert to binary selection using threshold on score or top_k
        for (idx, sc) in ranked:
            sel = sc >= args.threshold
            selections.append({"resume_id": resumes[idx]["id"], "job_id": job["id"], "score": sc, "selected": sel, "gender_proxy": resumes[idx].get("gender_proxy")})

    # compute aggregated metrics
    avg_prec = float(np.mean([r["precision_at_k"] for r in reports])) if reports else 0.0

    # fairness: prepare arrays
    y_true = [0 for _ in selections]
    y_pred = [1 if s["selected"] else 0 for s in selections]
    sens = [s.get("gender_proxy", "unknown") for s in selections]
    fairness = compute_fairness(y_true, y_pred, sens)

    out = {"avg_precision_at_k": avg_prec, "fairness": fairness, "per_job": reports}

    os.makedirs("artifacts", exist_ok=True)
    with open(os.path.join("artifacts", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # write a human-readable ranking report
    lines = []
    lines.append("AI Resume Screening - Run Report")
    lines.append("=")
    lines.append(f"avg_precision_at_k: {out.get('avg_precision_at_k')}")
    lines.append("Fairness metrics:")
    for k, v in out.get("fairness", {}).items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Per-job top-k rankings:")
    for job in out.get("per_job", []):
        lines.append("-")
        lines.append(f"Job: {job.get('job_id')}")
        lines.append(f"  precision_at_k: {job.get('precision_at_k')}")
        lines.append(f"  ndcg_at_k: {job.get('ndcg_at_k')}")
        lines.append("  top_k:")
        for i, tk in enumerate(job.get("top_k", []), start=1):
            lines.append(f"    {i}. {tk.get('resume_id')} | {tk.get('name')} | role={tk.get('role')} | score={tk.get('score'):.4f}")
            snippet = tk.get('snippet')
            if snippet:
                lines.append(f"       snippet: {snippet}")
    report_path = os.path.join("artifacts", "ranking.txt")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines))

    print(json.dumps(out, indent=2))


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resumes", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--relevance_threshold", type=float, default=0.5, 
                       help="Similarity threshold for considering a candidate relevant (default: 0.5)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--mode", choices=["baseline", "adversarial"], default="baseline")
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
