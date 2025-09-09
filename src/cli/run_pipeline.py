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


def main(args: argparse.Namespace) -> None:
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    resumes = load_jsonl(args.resumes)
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
        # metrics: if a proxy 'role' in resumes matches job title, use as ground truth
        true_ids = [r["id"] for r in resumes if r.get("role") and r.get("role").lower() in job.get("title", "").lower()]
        p_at_k = precision_at_k(true_ids, ids, args.top_k)
        ndcg = ndcg_at_k(true_ids, ids, args.top_k)
        reports.append({"job_id": job["id"], "precision_at_k": p_at_k, "ndcg_at_k": ndcg})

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

    print(json.dumps(out, indent=2))


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resumes", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--mode", choices=["baseline", "adversarial"], default="baseline")
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
