#!/usr/bin/env python3
"""Quick demo: Generate and view ground truth labels without full pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.eval.ground_truth import create_synthetic_ground_truth, save_ground_truth


def load_jsonl(path: str):
    """Load JSONL file."""
    records = []
    try:
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    except Exception as e:
        print(f"Error loading {path}: {e}")
    return records


def main():
    """Generate and display ground truth labels."""
    print("=" * 70)
    print("GROUND TRUTH LABEL GENERATION DEMO")
    print("=" * 70)
    
    # Load sample data
    resumes = load_jsonl("data/samples/resumes.jsonl")
    jobs = load_jsonl("data/samples/jobs.jsonl")
    
    print(f"\nLoaded {len(resumes)} resumes and {len(jobs)} jobs")
    print(f"Will generate {len(resumes) * len(jobs)} labels")
    
    # Generate synthetic ground truth
    print("\nGenerating synthetic ground truth labels...")
    ground_truth = create_synthetic_ground_truth(resumes, jobs)
    
    # Save to CSV
    import os
    os.makedirs("artifacts", exist_ok=True)
    save_ground_truth(ground_truth, "artifacts/ground_truth.csv")
    
    # Display summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    total_pairs = len(ground_truth)
    matched = sum(1 for gt in ground_truth if gt["label"] == 1)
    unmatched = total_pairs - matched
    avg_score = sum(gt["match_score"] for gt in ground_truth) / total_pairs if total_pairs > 0 else 0
    
    print(f"Total pairs:        {total_pairs}")
    print(f"Matched (label=1):  {matched} ({100*matched/total_pairs:.1f}%)")
    print(f"Unmatched (label=0):{unmatched} ({100*unmatched/total_pairs:.1f}%)")
    print(f"Avg match score:    {avg_score:.3f}")
    
    # Show breakdown by job
    print("\n" + "=" * 70)
    print("BREAKDOWN BY JOB")
    print("=" * 70)
    
    jobs_dict = {j["id"]: j.get("title", j["id"]) for j in jobs}
    
    for job_id in sorted(jobs_dict.keys()):
        job_labels = [gt for gt in ground_truth if gt["job_id"] == job_id]
        matched_for_job = sum(1 for gt in job_labels if gt["label"] == 1)
        
        print(f"\n{job_id}: {jobs_dict[job_id]}")
        print(f"  Total candidates: {len(job_labels)}")
        print(f"  Matched:          {matched_for_job}")
        
        # Show top candidates by score
        sorted_labels = sorted(job_labels, key=lambda x: x["match_score"], reverse=True)
        for i, gt in enumerate(sorted_labels[:3], 1):
            label_str = "✓ MATCH" if gt["label"] == 1 else "✗ No"
            print(f"    {i}. {gt['resume_id']:8} | {gt['match_score']:.3f} | {label_str:8} | skills:{gt['skill_match']:.2f} exp:{gt['experience_match']:.2f}")
    
    # Show sample rows from CSV
    print("\n" + "=" * 70)
    print("SAMPLE GROUND TRUTH DATA (first 10 rows from CSV)")
    print("=" * 70)
    
    import csv
    with open("artifacts/ground_truth.csv", 'r') as f:
        reader = csv.DictReader(f)
        print(f"{'Resume':<12} {'Job':<6} {'Label':<6} {'Score':<8} {'Skills':<8} {'Exp':<8} {'Edu':<8}")
        print("-" * 66)
        for i, row in enumerate(reader):
            if i >= 10:
                break
            print(f"{row['resume_id']:<12} {row['job_id']:<6} {row['label']:<6} {row['match_score']:<8} {row['skill_match']:<8} {row['experience_match']:<8} {row['education_match']:<8}")
    
    print("\n✓ Ground truth saved to: artifacts/ground_truth.csv")
    print("\n📝 Next steps:")
    print("   1. Review the CSV file and correct any labels if needed")
    print("   2. Run full pipeline: python -m src.cli.run_pipeline ...")
    print("   3. Check fairness metrics in artifacts/metrics.json")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
