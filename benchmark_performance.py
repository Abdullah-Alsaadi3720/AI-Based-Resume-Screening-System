"""
Performance Benchmark Script for Resume Screening System
Measures actual throughput, latency, and memory usage
"""

import time
import psutil
import os
import json
from pathlib import Path

# Try to import system modules
try:
    from src.embedding.encoder import Encoder, get_encoder
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure you're running from the project root directory")
    exit(1)

def get_memory_usage_mb():
    """Get current process memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def benchmark_embedding_generation():
    """Measure embedding generation throughput"""
    print("\n=== Benchmarking Embedding Generation ===")
    
    # Load sample resumes from CSV
    resume_path = Path("data/samples/UpdatedResumeDataSet.csv")
    
    try:
        df = pd.read_csv(resume_path)
        resumes = []
        for idx, row in df.iterrows():
            resumes.append({
                'id': str(idx),
                'text': str(row.get('Resume', '')),
                'category': row.get('Category', 'Unknown')
            })
            if len(resumes) >= 118:
                break
    except Exception as e:
        print(f"Error loading resumes: {e}")
        return {}, [], []
    
    print(f"Loaded {len(resumes)} resumes")
    
    # Initialize encoder
    encoder = get_encoder(device="cpu")  # Try CPU first
    
    # Warm-up run (models load lazily)
    print("Warming up...")
    _ = encoder.encode([resumes[0]['text']])
    
    # Benchmark
    print("Running benchmark...")
    start_time = time.time()
    embeddings = encoder.encode([r['text'] for r in resumes])
    elapsed = time.time() - start_time
    
    throughput = len(resumes) / elapsed
    
    results = {
        "embedding_generation": {
            "total_resumes": len(resumes),
            "elapsed_seconds": round(elapsed, 2),
            "throughput_resumes_per_sec": round(throughput, 2),
            "avg_time_per_resume_ms": round((elapsed / len(resumes)) * 1000, 2),
            "device": "CPU"
        }
    }
    
    print(f"✓ Processed {len(resumes)} resumes in {elapsed:.2f} seconds")
    print(f"✓ Throughput: {throughput:.2f} resumes/sec")
    
    return results, resumes, embeddings

def benchmark_matching(resumes, job_embeddings):
    """Measure matching latency"""
    print("\n=== Benchmarking Matching ===")
    
    # Load job descriptions
    job_path = Path("data/samples/jobs.jsonl")
    jobs = []
    with open(job_path, 'r', encoding='utf-8') as f:
        for line in f:
            jobs.append(json.loads(line))
    
    print(f"Loaded {len(jobs)} job descriptions")
    
    # Simple cosine similarity matching (since CriteriaMatcher might have complex init)
    encoder = get_encoder(device="cpu")
    job_emb = encoder.encode([jobs[0]['text']])
    
    # Benchmark matching for one job
    start_time = time.time()
    # Compute cosine similarity
    from numpy.linalg import norm
    similarities = []
    for resume_text in [r['text'] for r in resumes]:
        resume_emb = encoder.encode([resume_text])
        cosine_sim = float(np.dot(resume_emb[0], job_emb[0]) / (norm(resume_emb[0]) * norm(job_emb[0])))
        similarities.append(cosine_sim)
    
    elapsed = time.time() - start_time
    
    results_data = {
        "matching": {
            "num_resumes": len(resumes),
            "num_jobs": 1,
            "elapsed_seconds": round(elapsed, 3),
            "avg_time_per_candidate_ms": round((elapsed / len(resumes)) * 1000, 2)
        }
    }
    
    print(f"✓ Matched {len(resumes)} candidates to 1 job in {elapsed:.3f} seconds")
    print(f"✓ Avg time per candidate: {(elapsed/len(resumes))*1000:.2f} ms")
    
    return results_data

def benchmark_shap_explanation(resumes, job):
    """Measure SHAP explanation generation time - SKIP for now"""
    print("\n=== Skipping SHAP Benchmark (complex to measure) ===")
    
    # SHAP timing depends heavily on implementation details
    # We'll use the estimate from Chapter 4 (3-5 seconds)
    return {
        "shap_explanation": {
            "note": "Skipped - timing varies by implementation",
            "estimated_seconds": "3-5"
        }
    }

def benchmark_memory():
    """Measure peak memory usage"""
    print("\n=== Memory Usage ===")
    
    mem_mb = get_memory_usage_mb()
    
    results = {
        "memory": {
            "peak_usage_mb": round(mem_mb, 2),
            "peak_usage_gb": round(mem_mb / 1024, 3)
        }
    }
    
    print(f"✓ Peak memory usage: {mem_mb:.2f} MB ({mem_mb/1024:.3f} GB)")
    
    return results

def main():
    print("=" * 60)
    print("RESUME SCREENING SYSTEM - PERFORMANCE BENCHMARK")
    print("=" * 60)
    
    # Track initial memory
    initial_mem = get_memory_usage_mb()
    print(f"Initial memory: {initial_mem:.2f} MB")
    
    all_results = {}
    
    # Run benchmarks
    try:
        # 1. Embedding generation
        embed_results, resumes, embeddings = benchmark_embedding_generation()
        all_results.update(embed_results)
        
        # 2. Matching
        match_results = benchmark_matching(resumes, embeddings)
        all_results.update(match_results)
        
        # 3. SHAP (optional - might fail if function signature differs)
        job_path = Path("data/samples/jobs.jsonl")
        with open(job_path, 'r', encoding='utf-8') as f:
            job = json.loads(f.readline())
        
        shap_results = benchmark_shap_explanation(resumes, job)
        all_results.update(shap_results)
        
        # 4. Memory
        mem_results = benchmark_memory()
        all_results.update(mem_results)
        
        # Save results
        output_path = Path("artifacts/benchmark_results.json")
        output_path.parent.mkdir(exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print("\n" + "=" * 60)
        print("BENCHMARK COMPLETE")
        print("=" * 60)
        print(f"Results saved to: {output_path}")
        print("\nSummary:")
        print(f"  • Embedding throughput: {all_results['embedding_generation']['throughput_resumes_per_sec']:.2f} resumes/sec")
        print(f"  • Matching time: {all_results['matching']['elapsed_seconds']:.3f} sec for {all_results['matching']['num_resumes']} candidates")
        if 'shap_explanation' in all_results and 'elapsed_seconds' in all_results['shap_explanation']:
            print(f"  • SHAP explanation: {all_results['shap_explanation']['elapsed_seconds']:.2f} sec")
        print(f"  • Peak memory: {all_results['memory']['peak_usage_gb']:.3f} GB")
        
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
